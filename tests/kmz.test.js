import { test } from 'node:test';
import assert from 'node:assert/strict';
import { equirectRows, lonLatToPx, pxToLonLat } from '../js/geo.js';

test('KMZ rows: each row of the lat/lon image comes from the Mercator row at its latitude', () => {
  // a map about 5 km tall at 60° N, zoom 15 (about 2.4 m pixels there)
  const z = 15, lat0 = 60.02, lat1 = 59.975;
  const py0 = lonLatToPx(10, lat0, z)[1], H = Math.round(lonLatToPx(10, lat1, z)[1] - py0);
  const rows = equirectRows(H, py0, z);
  const top = pxToLonLat(0, py0, z)[1], bot = pxToLonLat(0, py0 + H, z)[1];
  let worst = 0, at = 0;
  for (let j = 0; j < H; j++) {
    const lat = top + ((bot - top) * (j + 0.5)) / H; // where Google Earth puts row j
    const back = pxToLonLat(0, py0 + rows[j], z)[1]; // where the source row really is
    assert.ok(Math.abs(back - lat) < 1e-9, `row ${j}`);
    const off = Math.abs(rows[j] - (j + 0.5));
    if (off > worst) { worst = off; at = j; }
  }
  // without the redraw the middle rows would be out by D² tan(lat) / 8R
  const D = (top - bot) * (Math.PI / 180) * 6371000, m = D / H;
  assert.ok(Math.abs(worst * m - (D * D * Math.tan((60 * Math.PI) / 180)) / (8 * 6371000)) < 0.1, `${(worst * m).toFixed(2)} m`);
  assert.ok(Math.abs(at - H / 2) < H * 0.02, 'largest in the middle');
  assert.ok(Math.abs(rows[0] - 0.5) < 0.01 && Math.abs(rows[H - 1] - (H - 0.5)) < 0.01, 'edges unchanged');
});
