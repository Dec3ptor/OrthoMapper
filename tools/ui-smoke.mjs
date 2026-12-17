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
  browser = await chromium.launch();
  for (const viewport of [{width:390,height:844},{width:844,height:390},{width:1440,height:900}]) {
    const page = await browser.newPage({viewport, serviceWorkers:'block'});
    const errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    await page.route(/arcgisonline|openstreetmap/,r=>r.abort());
    await page.goto('http://127.0.0.1:'+server.address().port);
    await page.waitForFunction(()=>!!window.__om);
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
    assert.deepEqual(errors,[]);
    await page.close();
    console.log('PASS',viewport.width+'x'+viewport.height);
  }
} finally {
  await browser?.close();
  await new Promise(r=>server.close(r));
}
