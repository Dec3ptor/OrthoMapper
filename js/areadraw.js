// The area to map, drawn on the map: tap the corners, drag them to adjust, and see how many photos
// the area takes before anything is processed. Only those photos are decoded, matched and aligned,
// and the map is cut to the area (see aoi.js and Project.setArea).
export function initAreaDraw({ L, map, parent = map, getProject, fmt, onChange, onPreview = () => {}, beforeOpen = () => {} }) {
  let mode = null; // null | 'draw' | 'edit'
  let pts = []; // [[lat, lng], ...] being drawn or edited
  let sheetWas = null;
  const CYAN = '#00e5ff', INK = '#0a2a2e';
  const shown = L.layerGroup().addTo(parent); // the area, and a veil outside it while the panel is open
  const edit = L.layerGroup().addTo(parent); // corners and midpoints
  const panel = document.createElement('div');
  panel.className = 'pick-panel tool-panel area-panel';
  panel.hidden = true;
  map.getContainer().appendChild(panel);
  L.DomEvent.disableClickPropagation(panel);
  L.DomEvent.disableScrollPropagation(panel);
  // the panel redraws on a click, which detaches the clicked button: stop Leaflet seeing a map tap
  L.DomEvent.on(panel, 'click', L.DomEvent.stopPropagation);
  const phone = () => matchMedia('(max-width: 800px)').matches;
  const fArea = (m2) => (m2 >= 1e4 ? `${fmt(m2 / 1e4, m2 < 1e5 ? 2 : 1)} ha` : `${fmt(m2, 0)} m²`);

  /** The area on the map: an outline, and a veil over everything outside it while editing. */
  function drawArea() {
    shown.clearLayers();
    const ll = mode ? pts : getProject()?.area;
    if (!ll || ll.length < 2) return;
    if (mode && ll.length >= 3) {
      const world = [[-85, -180], [-85, 180], [85, 180], [85, -180]];
      L.polygon([world, ll], { stroke: false, fillColor: INK, fillOpacity: 0.4, interactive: false }).addTo(shown);
    }
    const style = { color: INK, weight: 5, opacity: 0.45, fill: false, interactive: false };
    const line = { color: CYAN, weight: 2.5, dashArray: mode ? null : '7 6', fill: false, interactive: false };
    if (ll.length >= 3) { L.polygon(ll, style).addTo(shown); L.polygon(ll, line).addTo(shown); }
    else { L.polyline(ll, style).addTo(shown); L.polyline(ll, line).addTo(shown); }
  }

  function selection() {
    const p = getProject();
    return p?.ds?.ok ? p.areaSelection(pts.length >= 3 ? pts : null) : null;
  }
  /** Colour the photo markers by whether the area being drawn takes them. */
  function preview() { onPreview(mode ? selection() : null); }

  // ---------------- handles ----------------
  function vertex(p, i) {
    const h = L.marker(p, { draggable: true, keyboard: false, zIndexOffset: 2000, icon: L.divIcon({ className: `meas-vtx${mode === 'draw' && i === 0 ? ' first' : ''}`, iconSize: [26, 26] }) });
    h.on('drag', (e) => { const q = e.target.getLatLng(); pts[i] = [q.lat, q.lng]; drawArea(); });
    h.on('dragend', () => { handles(); renderPanel(); preview(); });
    if (mode === 'draw' && i === 0) h.on('click', () => { if (pts.length >= 3) finish(); });
    return h;
  }
  /** A dot halfway along each side: drag it to add a corner there. */
  function midpoint(i) {
    const a = pts[i], b = pts[(i + 1) % pts.length];
    const h = L.marker([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], { draggable: true, keyboard: false, zIndexOffset: 1900, icon: L.divIcon({ className: 'meas-vtx area-mid', iconSize: [22, 22] }) });
    let added = false;
    h.on('dragstart', () => { pts.splice(i + 1, 0, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]); added = true; });
    h.on('drag', (e) => { if (!added) return; const q = e.target.getLatLng(); pts[i + 1] = [q.lat, q.lng]; drawArea(); });
    h.on('dragend', () => { handles(); renderPanel(); preview(); });
    return h;
  }
  function handles() {
    edit.clearLayers();
    clearRubber();
    if (!mode) return;
    pts.forEach((p, i) => vertex(p, i).addTo(edit));
    if (mode === 'edit' && pts.length >= 3) pts.forEach((_, i) => midpoint(i).addTo(edit));
    drawArea();
  }
  let rubber = null;
  function rubberTo(latlng) {
    if (mode !== 'draw' || !pts.length) return;
    const line = [pts[pts.length - 1], [latlng.lat, latlng.lng]];
    if (pts.length > 1) line.push(pts[0]);
    if (!rubber) rubber = L.polyline(line, { color: CYAN, weight: 1.5, dashArray: '4 5', interactive: false }).addTo(map);
    else rubber.setLatLngs(line);
  }
  function clearRubber() { if (rubber) { map.removeLayer(rubber); rubber = null; } }

  // ---------------- the panel ----------------
  function renderPanel() {
    if (!mode) return;
    const p = getProject(), s = selection();
    const live = s && pts.length >= 3
      ? `<div class="mvals"><div><b>${fArea(s.areaM2)}</b><span>area</span></div><div><b>${s.used} of ${s.ticked}</b><span>photos used</span></div></div>` +
        (s.used < 2 ? '<p class="pick-status warn">No photos see this area: draw it over the photo positions.</p>' : '')
      : '';
    const built = p?.map ? '<p class="pick-status">Build the map again to map the new area.</p>' : '';
    // photos without a height above take-off: footprints from a guessed flying height until the photos are read
    const guess = p?.ds?.frame.groundGuess != null && !p.ds.groundMeasured && !p.recon && pts.length >= 3
      ? '<p class="pick-status">These photos do not record their height above the ground, so the count is a first guess: it is checked when the photos are read.</p>' : '';
    let h = `<header><span>Area to map</span><button data-act="cancel" aria-label="Close" title="Close">✕</button></header>`;
    if (mode === 'draw') {
      h += `<p class="pick-status">Tap the map at each corner of the area you want. Tap the first corner, or <i>Finish</i>, to close it. Only the photos that see it are processed.</p>${live}${guess}` +
        `<div class="row wrap"><button class="btn" data-act="undo" ${pts.length ? '' : 'disabled'}>Undo point</button>` +
        `<button class="btn primary" data-act="finish" ${pts.length >= 3 ? '' : 'disabled'}>Finish</button><button class="btn" data-act="cancel">Cancel</button></div>`;
    } else {
      h += `${live}${guess}<p class="pick-status">Drag a corner to move it, or a small dot between two corners to add one.</p>${built}` +
        `<div class="row wrap"><button class="btn primary" data-act="done" ${s?.used >= 2 ? '' : 'disabled'}>Use this area</button><button class="btn" data-act="redraw">Draw again</button>` +
        (p?.area ? '<button class="btn" data-act="clear">Map all of it</button>' : '') + '<button class="btn" data-act="cancel">Cancel</button></div>';
    }
    panel.innerHTML = h;
    panel.hidden = false;
  }
  panel.addEventListener('click', (e) => {
    const act = e.target.closest('[data-act]')?.dataset.act;
    if (act === 'undo') { pts.pop(); handles(); renderPanel(); preview(); }
    else if (act === 'finish') finish();
    else if (act === 'done') apply(pts);
    else if (act === 'redraw') { mode = 'draw'; pts = []; startDrawing(); handles(); renderPanel(); preview(); }
    else if (act === 'clear') apply(null);
    else if (act === 'cancel') close();
  });

  // ---------------- drawing ----------------
  function startDrawing() { map.getContainer().classList.add('measuring'); map.doubleClickZoom.disable(); }
  function stopDrawing() { map.getContainer().classList.remove('measuring'); map.doubleClickZoom.enable(); clearRubber(); }
  function addPoint(latlng) {
    const p = [latlng.lat, latlng.lng], last = pts[pts.length - 1];
    if (last && Math.abs(last[0] - p[0]) < 1e-10 && Math.abs(last[1] - p[1]) < 1e-10) return;
    pts.push(p);
    handles(); renderPanel(); preview();
  }
  function finish() {
    if (mode !== 'draw' || pts.length < 3) return;
    mode = 'edit';
    stopDrawing();
    handles(); renderPanel(); preview();
  }
  map.on('click', (e) => { if (mode === 'draw') addPoint(e.latlng); });
  map.on('dblclick', () => { if (mode === 'draw') finish(); });
  map.on('mousemove', (e) => { if (mode === 'draw') rubberTo(e.latlng); });
  document.addEventListener('keydown', (e) => {
    if (!mode || /INPUT|SELECT|TEXTAREA/.test(document.activeElement?.tagName)) return;
    if (e.key === 'Escape') close();
    else if (e.key === 'Enter') { if (mode === 'draw') finish(); else if (pts.length >= 3) apply(pts); }
    else if (e.key === 'Backspace' && mode === 'draw' && pts.length) { e.preventDefault(); pts.pop(); handles(); renderPanel(); preview(); }
  });

  /** Open the panel: edit the area there is, or draw one. */
  function open() {
    const p = getProject();
    if (!p?.ds?.ok) return;
    beforeOpen();
    pts = p.area ? p.area.map((q) => q.slice()) : [];
    mode = pts.length >= 3 ? 'edit' : 'draw';
    if (mode === 'draw') startDrawing();
    if (phone()) {
      const main = document.querySelector('main');
      sheetWas = !main.classList.contains('sheet-hidden');
      if (sheetWas) { main.classList.add('sheet-hidden'); setTimeout(() => map.invalidateSize(), 50); }
    }
    if (pts.length >= 3) map.fitBounds(L.latLngBounds(pts).pad(0.25), { maxZoom: 19 });
    handles(); renderPanel(); preview();
  }
  function close() {
    if (!mode) return;
    mode = null; pts = [];
    stopDrawing();
    edit.clearLayers();
    panel.hidden = true;
    if (sheetWas) { document.querySelector('main').classList.remove('sheet-hidden'); setTimeout(() => map.invalidateSize(), 50); }
    sheetWas = null;
    drawArea();
    preview();
  }
  function apply(ll) {
    const p = getProject();
    const sel = p.setArea(ll && ll.length >= 3 ? ll : null);
    close();
    onChange(sel);
  }
  /** Set the area from outside (a file) and show it. */
  function set(ll) { apply(ll); if (ll) map.fitBounds(L.latLngBounds(ll).pad(0.25), { maxZoom: 19 }); }

  return { open, close, set, redraw: drawArea, isOpen: () => !!mode, summary: (sel) => (sel && getProject()?.area ? `${fArea(sel.areaM2)}, ${sel.used} of ${sel.ticked} photos` : '') };
}
