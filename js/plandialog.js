// The Survey plan dialog: sheet, background, what to show and the title block, with a live preview of
// each sheet; downloads the PDF or the QGIS package with the same settings.
import { previewPlan, buildPlanPDF } from './plan.js';
import { buildQgisPackage, surveyExtent } from './qgispack.js';
import { sheetLayout, fitScale, SCALES } from './sheet.js';
import { download, baseName } from './exports.js';

const KEY = 'orthomapper.plan';

export function initPlanDialog({ getProject, tools, toast, report, isBusy, setBusy }) {
  const dlg = document.getElementById('planDialog');
  if (!dlg) return null;
  const q = (s) => dlg.querySelector(s), qa = (s) => [...dlg.querySelectorAll(s)];
  const canvas = q('#planCanvas'), status = q('#planStatus'), info = q('#planInfo'), wait = q('.plan-wait');
  let sheet = 0, pages = 1, timer = 0, token = 0, working = false;

  const load = () => { try { return JSON.parse(localStorage.getItem(KEY) || '{}'); } catch { return {}; } };
  function read() {
    const o = { show: {}, fields: {} };
    for (const el of qa('[data-p]')) o[el.dataset.p] = el.type === 'checkbox' ? el.checked : el.value;
    for (const el of qa('[data-s]')) o.show[el.dataset.s] = el.checked;
    for (const el of qa('[data-f]')) o.fields[el.dataset.f] = el.value.trim();
    return o;
  }
  function write(o) {
    for (const el of qa('[data-p]')) if (o[el.dataset.p] != null && el.dataset.p !== 'scale') { if (el.type === 'checkbox') el.checked = !!o[el.dataset.p]; else el.value = o[el.dataset.p]; }
    for (const el of qa('[data-s]')) if (o.show?.[el.dataset.s] != null) el.checked = !!o.show[el.dataset.s];
    // the site-specific fields start empty for each survey, the people stay
    for (const el of qa('[data-f]')) if (o.fields?.[el.dataset.f] != null && ['drawn_by', 'checked_by', 'client'].includes(el.dataset.f)) el.value = o.fields[el.dataset.f];
  }
  /** The settings as drawPlan and buildQgisPackage take them. */
  function options() {
    const o = read();
    return {
      paper: o.paper, orient: o.orient, scale: +o.scale || 0, background: o.background, dpi: +o.dpi || 200,
      contours: !!o.show.contours, contourStep: +o.contourStep || 0, notes: o.notes,
      show: { measures: o.show.measures, sections: o.show.sections, labels: o.show.labels, gcps: o.show.gcps, outline: o.show.outline, photos: o.show.photos, gridLines: o.show.gridLines },
      sheets: o.extraSheets ? 'all' : 'plan', fields: { ...o.fields, date: o.fields.date || new Date().toISOString().slice(0, 10) },
    };
  }
  /** The scale list: fit to the sheet, then the standard scales near it. */
  function fillScales(keep = true) {
    const sel = q('[data-p="scale"]'), was = keep ? sel.value : '0';
    const p = getProject(), sd = tools.surveyData();
    if (!sd) return;
    const L = sheetLayout(q('[data-p="paper"]').value, q('[data-p="orient"]').value);
    const fit = fitScale(surveyExtent(sd, p), L.map[2], L.map[3]);
    const near = SCALES.filter((s) => s >= fit / 10 && s <= fit * 10 && s !== fit);
    sel.innerHTML = `<option value="0">Fit the sheet (1:${fit.toLocaleString('en-GB')})</option>` + near.map((s) => `<option value="${s}">1:${s.toLocaleString('en-GB')}${s < fit ? ' (part of the site)' : ''}</option>`).join('');
    sel.value = [...sel.options].some((o) => o.value === was) ? was : '0';
  }
  function preview() {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const p = getProject();
      if (!dlg.open || !p?.map) return;
      const my = ++token, o = options();
      const L = sheetLayout(o.paper, o.orient), box = q('.plan-preview');
      const w = Math.max(200, box.clientWidth - 16), h = Math.max(200, Math.min(window.innerHeight - 300, w * 1.4));
      const k = Math.min(w / L.W, h / L.H) * Math.min(2, window.devicePixelRatio || 1);
      const off = document.createElement('canvas');
      wait.hidden = false;
      try {
        const r = await previewPlan(p, tools, o, off, k, sheet);
        if (my !== token || !r) return;
        pages = r.pages;
        if (sheet >= pages) { sheet = pages - 1; preview(); return; }
        canvas.width = off.width; canvas.height = off.height;
        canvas.getContext('2d').drawImage(off, 0, 0);
        canvas.style.aspectRatio = `${L.W} / ${L.H}`;
        q('#planSheet').textContent = `Sheet ${sheet + 1} of ${pages}`;
        q('[data-act="prev"]').disabled = sheet === 0; q('[data-act="next"]').disabled = sheet >= pages - 1;
        info.textContent = `${o.paper} ${o.orient}, 1:${r.scale.toLocaleString('en-GB')}. ${pages > 1 ? `Sheet 1 is the plan; ${pages - 1} more with the measurements and sections.` : ''}`;
      } catch (e) { if (my === token) { status.textContent = `Preview failed: ${e.message || e}`; status.className = 'small bad'; } } finally { if (my === token) wait.hidden = true; }
    }, 250);
  }
  function changed(e) {
    localStorage.setItem(KEY, JSON.stringify(read()));
    if (e?.target?.dataset.p === 'paper' || e?.target?.dataset.p === 'orient') fillScales(false);
    preview();
  }

  function open() {
    const p = getProject(), sd = p?.map ? tools.surveyData() : null;
    if (!sd) { toast('Build the map first.'); return; }
    write(load());
    for (const el of qa('[data-f]')) if (!['drawn_by', 'checked_by', 'client'].includes(el.dataset.f)) el.value = '';
    q('[data-f="date"]').value = new Date().toISOString().slice(0, 10);
    q('[data-f="title"]').placeholder = `Drone survey ${p.ds?.images?.[0]?.meta?.time ? new Date(p.ds.images[0].meta.time).toISOString().slice(0, 10) : ''}`.trim();
    // heights: only with a height grid; the datum only with ground control
    for (const v of ['ortho-height', 'ortho-slope', 'height', 'slope']) q(`[data-p="background"] option[value="${v}"]`).disabled = sd.flat;
    if (sd.flat && q('[data-p="background"]').value !== 'none') q('[data-p="background"]').value = 'ortho';
    q('[data-s="contours"]').disabled = sd.flat; q('[data-p="contourStep"]').disabled = sd.flat;
    q('[data-p="contourStep"]').placeholder = sd.flat ? '–' : `auto (${+sd.contourStep.toFixed(2)})`;
    q('[data-gcp-only]').hidden = !sd.abs;
    status.textContent = ''; status.className = 'small';
    sheet = 0;
    fillScales(false);
    dlg.showModal();
    preview();
  }

  async function run(kind) {
    if (working || isBusy()) return;
    const p = getProject();
    const o = options();
    working = true; setBusy(true);
    q('#planPdf').disabled = true; q('#planQgis').disabled = true;
    status.className = 'small';
    const prog = ({ label, f }) => { status.textContent = `${label}… ${Math.round(f * 100)}%`; };
    const base = baseName(p);
    try {
      if (kind === 'pdf') {
        const r = await buildPlanPDF(p, tools, o, prog);
        download(r.blob, `${base}_plan_${o.paper}.pdf`);
        status.textContent = `PDF: ${r.pages} sheet${r.pages > 1 ? 's' : ''}, 1:${r.scale.toLocaleString('en-GB')} on ${o.paper}, ${(r.blob.size / 1048576).toFixed(1)} MB.`;
      } else {
        const mem = p.memMB || 2048;
        const r = await buildQgisPackage(p, tools, { plan: o, base: base.replace(/[^\w.-]+/g, '_'), onProgress: prog, maxMP: Math.max(60, Math.min(300, mem / 12)) });
        download(r.blob, r.name);
        status.textContent = `QGIS package: ${(r.blob.size / 1048576).toFixed(1)} MB, photo map at ${+(r.sizes.res * 100).toFixed(1)} cm. Unzip it and open the .qgs file in QGIS.`;
      }
    } catch (e) { report(e); status.textContent = `Failed: ${e.message || e}`; status.className = 'small bad'; } finally {
      working = false; setBusy(false);
      q('#planPdf').disabled = false; q('#planQgis').disabled = false;
    }
  }

  q('.ai-close').addEventListener('click', () => dlg.close());
  dlg.addEventListener('click', (e) => { if (e.target === dlg) dlg.close(); });
  dlg.addEventListener('cancel', (e) => { if (working) e.preventDefault(); });
  dlg.addEventListener('change', changed);
  dlg.addEventListener('input', (e) => { if (e.target.matches('input[data-f], textarea')) changed(e); });
  q('[data-act="prev"]').addEventListener('click', () => { if (sheet > 0) { sheet--; preview(); } });
  q('[data-act="next"]').addEventListener('click', () => { if (sheet < pages - 1) { sheet++; preview(); } });
  q('#planPdf').addEventListener('click', () => run('pdf'));
  q('#planQgis').addEventListener('click', () => run('qgis'));
  window.addEventListener('resize', () => { if (dlg.open) preview(); });
  return { open, options, get sheet() { return sheet; }, get pages() { return pages; } };
}
