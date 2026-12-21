// The 3D view's "Detect" button: finds things in the splats, outlines and labels them over the
// model, lists them and saves them. AI (aiDetect.js: Segment Anything and CLIP in the browser, the
// splats' heights to check them) finds anything; Quick (siteDetect.js: rules on heights, colours
// and the splats' shapes) needs no download but knows only buildings, trees, pools and solar panels.
import { detectSite, siteGeoJSON } from './siteDetect.js';
import { detectAI, aiWay } from './aiDetect.js';
import { modelScale } from './measurePanel.js';

const COLOURS = { building: '#ff6b6b', tree: '#5ee38a', pool: '#4cc3ff', solar: '#ffd43b' };
const PLURAL = { building: 'Buildings', tree: 'Trees', pool: 'Pools', solar: 'Solar' };
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

export function sitePanel(root, getScene, { name = () => 'model', save = null } = {}) {
  const start = document.createElement('button');
  start.className = 'btn small sm-start sd-start';
  start.hidden = true;
  start.textContent = 'Detect';
  start.title = 'Find, outline and name the things in the model';
  root.querySelector('.v3-bar').prepend(start);
  const panel = document.createElement('section');
  panel.className = 'sm-panel sd-panel';
  panel.hidden = true;
  panel.innerHTML = `
    <div class="sm-row"><strong>Detect</strong><select data-mode aria-label="How"><option value="ai">AI: anything</option><option value="quick">Quick: buildings, trees, pools</option></select><button data-close>Done</button></div>
    <div class="sm-row" data-airow><input data-words type="text" placeholder="Also look for… (e.g. trampoline, boat)" aria-label="Also look for"><button data-go>Find</button></div>
    <div class="sd-types"></div>
    <output aria-live="polite"></output>
    <ol class="sd-list"></ol>
    <div class="sm-row"><small data-note></small><button data-geo disabled>GeoJSON</button><button data-txt disabled>Report</button></div>`;
  const overlay = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  overlay.classList.add('sm-overlay', 'sd-overlay');
  root.append(overlay, panel);
  const $ = (q) => panel.querySelector(q), out = $('output'), list = $('.sd-list'), types = $('.sd-types');
  let result = null, source = null, selected = 0, busy = false;
  const shown = {};
  const active = () => !panel.hidden;
  const MODE = 'orthomapper.detectMode', mode = $('[data-mode]'), words = $('[data-words]');
  try { mode.value = localStorage.getItem(MODE) === 'quick' ? 'quick' : 'ai'; } catch { /* ignore */ }
  const typesOf = (r) => r.types || Object.keys(PLURAL).map((t) => ({ key: t, label: PLURAL[t], colour: COLOURS[t], count: r.items.filter((it) => it.type === t).length }));
  const colourOf = (t) => (result?.types?.find((x) => x.key === t)?.colour) || COLOURS[t] || '#9aa8ad';
  const airow = () => { $('[data-airow]').hidden = mode.value !== 'ai'; };
  airow();
  mode.onchange = () => { try { localStorage.setItem(MODE, mode.value); } catch { /* ignore */ } airow(); run(true); };
  $('[data-go]').onclick = () => run(true);
  words.onkeydown = (e) => { if (e.key === 'Enter') run(true); };

  function close() {
    panel.hidden = true; root.classList.remove('sd-open'); overlay.replaceChildren(); selected = 0;
    start.hidden = !getScene();
  }
  start.onclick = () => run(false);
  const STAGE = { load: 'Starting the AI…', look: 'Looking at the picture…', outline: 'Outlining things', name: 'Naming them (each seen from above and from three sides)' };
  function run(again) {
    const scene = getScene();
    if (!scene || busy) return;
    panel.hidden = false; root.classList.add('sd-open');
    if (!again && result && source === scene.S) { fill(); draw(); return; }
    busy = true; result = null; selected = 0; list.replaceChildren(); types.replaceChildren(); overlay.replaceChildren();
    $('[data-geo]').disabled = $('[data-txt]').disabled = $('[data-go]').disabled = mode.disabled = true;
    const k = modelScale(scene.S) || 1, done = (r) => { result = r; result.metric = !!scene.metric || k !== 1; source = scene.S; fill(); };
    const finish = () => { busy = false; $('[data-go]').disabled = mode.disabled = false; draw(); };
    if (mode.value === 'ai') {
      const way = aiWay();
      out.textContent = 'Drawing the model from above…';
      $('[data-note]').textContent = way.crashed ? 'Last time the page was closed in the middle (out of memory, most likely), so this run goes more carefully: slower, the same result.' : '';
      setTimeout(() => {
        detectAI(scene, {
          k, words: words.value, careful: way.careful,
          onProgress: (stage, f, info) => {
            out.textContent = stage === 'download'
              ? `Getting the AI models (first time only${info.mb ? `, about ${Math.round(info.mb)} MB` : ''})… ${Math.round(100 * f)}%`
              : `${STAGE[stage] || 'Working'}${f != null && stage !== 'load' && stage !== 'look' ? `… ${Math.round(100 * f)}%` : ''}`;
          },
        }).then(done, (e) => { out.textContent = `The AI could not run (${e.message}). Quick still works: pick it above.`; }).finally(finish);
      }, 30);
      return;
    }
    out.textContent = 'Looking at the splats…';
    // let the message show before the work (a second or two on a phone)
    setTimeout(() => {
      try { done(detectSite(scene, { k, compass: !!scene.metric })); } catch (e) { out.textContent = e.message; }
      finish();
    }, 30);
  }
  $('[data-close]').onclick = close;
  function fill() {
    const r = result, T = typesOf(r);
    for (const t of T) if (shown[t.key] == null) shown[t.key] = true;
    types.innerHTML = T.map((t) => `<label class="sd-chip" style="--c:${t.colour}"><input type="checkbox" data-t="${esc(t.key)}"${shown[t.key] ? ' checked' : ''}> ${esc(t.label)} ${t.count}</label>`).join('');
    if (r.types) out.textContent = r.summary;
    else {
      const t = r.totals, f = (v) => Math.round(v).toLocaleString();
      out.textContent = r.items.length
        ? `Roofs ${f(t.roof)} m² · trees ${f(t.tree)} m² · lawn ${f(t.lawn)} m² · pools ${f(t.pool)} m²` + (r.slope.degrees >= 1 ? ` · ground slopes ${r.slope.degrees.toFixed(0)}°${r.slope.towards ? ` to the ${r.slope.towards}` : ''}` : '')
        : 'Nothing found. Detecting works on sites seen from above (drone maps).';
    }
    $('[data-note]').textContent = (r.types ? 'Found by AI from the view from above: check before relying on it.' : 'Automatic and rough: check before relying on it.') + (r.metric ? '' : ' Sizes assume the model is in metres.');
    $('[data-geo]').disabled = $('[data-txt]').disabled = !r.items.length;
    list.innerHTML = r.items.map((it) => `<li data-id="${it.id}" style="--c:${colourOf(it.type)}"${shown[it.type] ? '' : ' hidden'}><button>${esc(it.name)}<small>${esc(it.lines.join(' · '))}</small></button></li>`).join('');
  }
  types.addEventListener('change', (e) => {
    const t = e.target.dataset.t;
    if (!t) return;
    shown[t] = e.target.checked;
    for (const li of list.children) li.hidden = !shown[result.items[li.dataset.id - 1].type];
    draw();
  });
  list.addEventListener('click', (e) => {
    const li = e.target.closest('li');
    if (!li) return;
    selected = selected === +li.dataset.id ? 0 : +li.dataset.id;
    for (const x of list.children) x.classList.toggle('on', +x.dataset.id === selected);
    draw();
  });
  const download = (blob, file) => {
    if (save) return save(blob, file);
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = file; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  };
  const base = () => String(name() || 'model').replace(/\.[^.]+$/, '').replace(/[^\w-]+/g, '_');
  $('[data-geo]').onclick = () => {
    const g = siteGeoJSON(result);
    g.note = 'Coordinates are the model’s own, in metres' + (result.metric ? '' : ' (assumed)') + '. Detected automatically from the splats: rough.';
    download(new Blob([JSON.stringify(g, null, 1)], { type: 'application/geo+json' }), `${base()}_detected.geojson`);
  };
  $('[data-txt]').onclick = () => {
    const r = result, L = [`Detected in ${name()}`, `(automatic and rough${r.metric ? '' : '; sizes assume the model is in metres'})`, ''];
    L.push(out.textContent, '');
    for (const it of r.items) L.push(`${it.name}: ${it.lines.join('; ')}`);
    download(new Blob([L.join('\n') + '\n'], { type: 'text/plain' }), `${base()}_detected.txt`);
  };

  // ---- the outlines and labels over the model ----
  function draw() {
    const scene = getScene();
    start.hidden = !scene;
    if (!active()) return;
    if (!scene) { close(); return; }
    if (!result || source !== scene.S) { overlay.replaceChildren(); return; }
    const xy = [0, 0, 0], P = (p) => (scene.project(p[0], p[1], p[2], xy) ? [xy[0], xy[1]] : null);
    let lines = '', placed = [], labels = '';
    const items = result.items.filter((it) => shown[it.type]);
    for (const it of items) {
      const pts = it.outline.map(P), on = it.id === selected;
      // draw the outline in runs of points that are in front of the camera
      let run = [];
      const flush = () => { if (run.length > 1) lines += `<polyline points="${run.map((q) => q[0].toFixed(1) + ',' + q[1].toFixed(1)).join(' ')}" fill="none" stroke="${colourOf(it.type)}" stroke-width="${on ? 4 : 2}" stroke-linejoin="round" opacity="${selected && !on ? 0.45 : 0.95}"/>`; run = []; };
      for (let i = 0; i <= pts.length; i++) { const q = pts[i % pts.length]; if (q) run.push(q); else flush(); }
      flush();
    }
    // labels: the chosen thing first, then buildings, pools, solar, trees (largest first); none overlapping
    const order = [...items].sort((a, b) => (b.id === selected) - (a.id === selected) || 0);
    for (const it of order) {
      const q = P(it.top);
      if (!q) continue;
      const on = it.id === selected;
      const text = on ? [it.name, ...it.lines] : it.type === 'tree' && !result.types ? [`${it.height.toFixed(0)} m tree`] : [it.name, it.lines[0]];
      const w = Math.max(...text.map((s) => s.length)) * 6.6 + 10, h = text.length * 15 + 6;
      const box = [q[0] - w / 2, q[1] - h - 8, w, h];
      if (placed.some((b) => box[0] < b[0] + b[2] && b[0] < box[0] + box[2] && box[1] < b[1] + b[3] && b[1] < box[1] + box[3])) continue;
      placed.push(box);
      labels += `<g><circle cx="${q[0].toFixed(1)}" cy="${q[1].toFixed(1)}" r="3" fill="${colourOf(it.type)}"/><rect x="${box[0].toFixed(1)}" y="${box[1].toFixed(1)}" width="${w.toFixed(0)}" height="${h}" rx="6" fill="#0e1c22e0" stroke="${colourOf(it.type)}"/>` +
        text.map((s, i) => `<text x="${q[0].toFixed(1)}" y="${(box[1] + 16 + i * 15).toFixed(1)}" text-anchor="middle" fill="${i ? '#d6e6ea' : 'white'}" font-size="${i ? 11.5 : 12.5}" font-weight="${i ? 500 : 700}">${esc(s)}</text>`).join('') + '</g>';
    }
    overlay.innerHTML = lines + labels;
  }
  return { draw, close, active };
}
