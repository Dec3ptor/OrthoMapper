// Responsive UI smoke test. Requires Playwright + Chromium, like tools/e2e.mjs.
// node tools/ui-smoke.mjs
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { createServer } from 'node:http';
import { readFileSync, statSync } from 'node:fs';
import { resolve, extname, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
const { chromium } = createRequire(import.meta.url)('playwright');
const root = fileURLToPath(new URL('../', import.meta.url));
const types = { '.html':'text/html', '.js':'text/javascript', '.css':'text/css', '.svg':'image/svg+xml', '.png':'image/png', '.webmanifest':'application/manifest+json' };
const server = createServer((req,res) => {
  try {
    const pathname = decodeURIComponent(new URL(req.url,'http://localhost').pathname);
    const p = resolve(root, '.' + (pathname.endsWith('/') ? pathname+'index.html' : pathname));
    if (!p.startsWith(resolve(root)+sep) || !statSync(p).isFile()) throw Error('Not a file');
    res.writeHead(200,{'content-type':types[extname(p)] || 'application/octet-stream'});
    res.end(readFileSync(p));
  } catch { res.writeHead(404); res.end(); }
});
await new Promise(r=>server.listen(0,'127.0.0.1',r));
let browser;
try {
  browser = await chromium.launch({executablePath:process.env.CHROMIUM_PATH});
  for (const viewport of [{width:390,height:844},{width:844,height:390},{width:1440,height:900}]) {
    const page = await browser.newPage({viewport, serviceWorkers:'block'});
    const errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    await page.route(/arcgisonline|openstreetmap/,r=>r.abort());
    await page.goto('http://127.0.0.1:'+server.address().port);
    await page.waitForFunction(()=>!!window.__om);
    for (const id of ['splatQuality','v3MakeQuality','v3Splat']) {
      assert.equal(await page.locator('#'+id+' option[value="adaptive"]').count(),1);
      assert.equal(await page.locator('#'+id+' option[value="surface"]').count(),1);
    }
    assert.equal(await page.locator('#splatQuality').inputValue(),'standard');
    assert.equal(await page.locator('#cardInput').isVisible(),true);
    assert.equal(await page.locator('[data-step="cardBuild"]').isDisabled(),true);
    for (const view of ['tools','map','split']) {
      await page.locator('.view-switch [data-view="'+view+'"]').click();
      assert.equal(await page.locator('main').getAttribute('data-view'),view);
      assert.equal(await page.locator('#side').isVisible(),view!=='map');
      assert.equal(await page.locator('#map').isVisible(),view!=='tools');
      assert.equal(await page.locator('.view-switch [data-view="'+view+'"]').getAttribute('aria-pressed'),'true');
    }
    await page.locator('#tabPlan').click();
    await page.locator('#mDraw').click();
    await page.waitForFunction(()=>!document.getElementById('drawTools').hidden);
    await page.evaluate(()=>window.__om.map.setView([-37.7,176.1],17,{animate:false}));
    const map = page.locator('#map');
    const box = await map.boundingBox();
    for (const [x,y] of [[.35,.25],[.65,.25],[.55,.45]]) {
      await map.click({position:{x:Math.round(box.width*x),y:Math.round(box.height*y)}});
    }
    await page.waitForFunction(()=>document.querySelectorAll('#mStats .stat').length>0);
    await page.locator('#finishDrawing').click();
    assert.equal(await page.locator('#drawTools').isVisible(),false);
    await page.locator('.view-switch [data-view="tools"]').click();
    await page.locator('[data-step="missionExport"]').click();
    assert.equal(await page.locator('#mExportKmz').isVisible(),true);
    assert.equal(await page.locator('#mExportKml').isVisible(),true);
    await page.locator('#tabProcess').click();
    assert.equal(await page.locator('#cardInput').isVisible(),true);
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
    // Keep the file pickers and loaders covered when integrating the mobile workspace.
    for (const id of ['pickProject','pickSplats','pickFiles','pickDir']) {
      assert.ok(await page.locator('label:has(#'+id+')').isVisible(),id);
    }
    const splats = Buffer.alloc(100*32);
    for (let i=0;i<100;i++) {
      const offset=i*32;
      [i%10, Math.floor(i/10), 0, .1, .1, .1].forEach((x,j)=>splats.writeFloatLE(x,offset+j*4));
      splats.set([70,150,210,255,255,128,128,128],offset+24);
    }
    await page.locator('.view-switch [data-view="tools"]').click();
    await page.setInputFiles('#pickSplats',{name:'grid.splat',mimeType:'application/octet-stream',buffer:splats});
    await page.waitForFunction(()=>window.__om.project.splatFile?.n===100 && !document.querySelector('#pickSplats').disabled);
    assert.ok(await page.locator('#sfPlace').isVisible());
    assert.ok(await page.locator('#map').isVisible());
    await page.locator('#sfDone').click();
    await page.locator('#sfView3d').waitFor({state:'visible'});
    const projectBytes = await page.evaluate(async () => {
      const {saveProject}=await import('./js/projectfile.js');
      const {blob}=await saveProject({prep:new Map(),ds:{images:[], cameras:{}, ok:false},store:{tiles:new Map()},cache3d:{cloud:{xyz:new Float32Array([1,2,3])}}});
      return [...new Uint8Array(await blob.arrayBuffer())];
    });
    await page.setInputFiles('#pickProject',{name:'saved.omproj',mimeType:'application/octet-stream',buffer:Buffer.from(projectBytes)});
    await page.waitForFunction(()=>document.querySelector('#projectStatus').textContent.includes('Opened saved.omproj'));
    assert.equal(await page.evaluate(()=>window.__om.project.cache3d.cloud.xyz[2]),3);
    assert.deepEqual(errors,[]);
    await page.close();
    console.log('PASS',viewport.width+'x'+viewport.height);
  }
} finally {
  await browser?.close();
  await new Promise(r=>server.close(r));
}
