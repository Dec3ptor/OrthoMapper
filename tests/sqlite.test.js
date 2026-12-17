import { test } from 'node:test';
import assert from 'node:assert/strict';
import { writeFileSync, mkdtempSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { SqliteWriter, varint, record } from '../js/sqlite.js';

let sqlite = null;
try { sqlite = await import('node:sqlite'); } catch { /* older Node: the file checks are skipped */ }

async function open(blob) {
  const dir = mkdtempSync(join(tmpdir(), 'om-sqlite-'));
  const f = join(dir, 'x.sqlite');
  writeFileSync(f, new Uint8Array(await blob.arrayBuffer()));
  const db = new sqlite.DatabaseSync(f);
  return { db, done: () => { db.close(); rmSync(dir, { recursive: true }); } };
}

test('varints and records', () => {
  assert.deepEqual([...varint(0)], [0]);
  assert.deepEqual([...varint(127)], [127]);
  assert.deepEqual([...varint(128)], [0x81, 0]);
  assert.equal(varint(-1).length, 9);
  // header size 4: three serial types (int8, text 'hi' = 17, NULL)
  assert.deepEqual([...record([5, 'hi', null])], [4, 1, 17, 0, 5, 104, 105]);
});

test('tables, indexes and large values read back intact, and pass integrity_check', { skip: !sqlite }, async () => {
  const w = new SqliteWriter({ applicationId: 0x47504b47, userVersion: 10200 });
  // integer primary key with negative ids, and a text primary key (its own index)
  w.table('srs', 'CREATE TABLE srs (name TEXT NOT NULL, id INTEGER NOT NULL PRIMARY KEY, def TEXT)', [['a', -1, 'x'], ['b', 0, 'y'], ['c', 4326, 'z'.repeat(9000)]], { rowid: 1 });
  w.table('contents', 'CREATE TABLE contents (table_name TEXT NOT NULL PRIMARY KEY, kind TEXT, ident TEXT UNIQUE, minx DOUBLE)', [['tiles', 'raster', 'T', 1], ['zeta', 'features', null, 2.5], ['alpha', 'features', 'A', -3]], { indexes: [[0], [2]], real: [3] });
  // many rows, blobs of every size (overflow chains) and a three-column unique index
  const rows = [];
  let seed = 1;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed; };
  for (let z = 0; z < 4; z++) for (let x = 0; x < 60; x++) for (let y = 0; y < 60; y++) {
    if (rnd() % 3) continue;
    const n = rnd() % 40000, b = new Uint8Array(n);
    for (let i = 0; i < n; i += 97) b[i] = (i + z) & 255;
    rows.push([rows.length + 1, z, x, y, b]);
  }
  w.table('tiles', 'CREATE TABLE tiles (id INTEGER PRIMARY KEY AUTOINCREMENT, zoom_level INTEGER NOT NULL, tile_column INTEGER NOT NULL, tile_row INTEGER NOT NULL, tile_data BLOB NOT NULL, UNIQUE (zoom_level, tile_column, tile_row))', rows, { rowid: 0, indexes: [[1, 2, 3]] });
  w.table('sqlite_sequence', 'CREATE TABLE sqlite_sequence(name,seq)', [['tiles', rows.length]]);
  // enough tables that the schema itself spans several pages
  for (let t = 0; t < 40; t++) w.table(`t${t}`, `CREATE TABLE t${t} (k TEXT PRIMARY KEY, v REAL, note TEXT) /* ${'pad '.repeat(30)} */`, [[`k${t}`, t / 3, 'n']], { indexes: [[0]], real: [1] });
  const { db, done } = await open(w.finish());
  try {
    assert.equal(db.prepare('PRAGMA integrity_check').get().integrity_check, 'ok');
    assert.equal(db.prepare('PRAGMA application_id').get().application_id, 0x47504b47);
    assert.equal(db.prepare('PRAGMA user_version').get().user_version, 10200);
    assert.deepEqual(db.prepare('SELECT id, name, length(def) n FROM srs ORDER BY id').all().map((r) => [r.id, r.name, r.n]), [[-1, 'a', 1], [0, 'b', 1], [4326, 'c', 9000]]);
    assert.equal(db.prepare("SELECT kind FROM contents WHERE table_name = 'zeta'").get().kind, 'features');
    assert.equal(db.prepare("SELECT minx FROM contents WHERE ident = 'T'").get().minx, 1);
    assert.equal(db.prepare('SELECT count(*) n FROM tiles').get().n, rows.length);
    for (const k of [0, 17, rows.length >> 1, rows.length - 1]) {
      const r = rows[k], got = db.prepare('SELECT tile_data d FROM tiles WHERE zoom_level = ? AND tile_column = ? AND tile_row = ?').get(r[1], r[2], r[3]);
      assert.deepEqual(new Uint8Array(got.d), r[4]);
    }
    assert.equal(db.prepare("SELECT v FROM t39 WHERE k = 'k39'").get().v, 13);
    // the file stays writable: SQLite can add to every table and index
    db.exec("INSERT INTO tiles (zoom_level, tile_column, tile_row, tile_data) VALUES (9, 9, 9, x'00'); INSERT INTO contents VALUES ('new', 'features', 'N', 0)");
    assert.throws(() => db.exec("INSERT INTO contents VALUES ('tiles', 'x', 'Q', 0)"), /UNIQUE/);
    assert.equal(db.prepare('PRAGMA integrity_check').get().integrity_check, 'ok');
  } finally { done(); }
});

test('a GeoPackage: required tables, geometries, tiles and styles', { skip: !sqlite }, async () => {
  const { GeoPackage, geomBlob } = await import('../js/gpkg.js');
  const g = new GeoPackage();
  g.features('lines', { type: 'LINESTRING', z: true, epsg: 27700, fields: [['name', 'TEXT'], ['length_m', 'REAL']], rows: [{ geom: [[530000, 180000, 10], [530050, 180040, 12]], attrs: { name: 'A', length_m: 64 } }] });
  g.attributes('samples', { fields: [['d', 'REAL']], rows: [{ attrs: { d: 0 } }, { attrs: { d: 0.5 } }] });
  g.tiles('ortho', { epsg: 32630, x0: 600000, y1: 5700128, cols: 1, rows: 1, res0: 0.5, zooms: [0, 1], tiles: [{ zoom: 0, col: 0, row: 0, data: new Uint8Array([1, 2, 3]) }], bounds: [600000, 5700000, 600128, 5700128] });
  g.style('lines', '<qgis/>');
  const { db, done } = await open(await g.finish());
  try {
    assert.equal(db.prepare('PRAGMA integrity_check').get().integrity_check, 'ok');
    assert.deepEqual(db.prepare('SELECT srs_id FROM gpkg_spatial_ref_sys ORDER BY srs_id').all().map((r) => r.srs_id), [-1, 0, 4326, 27700, 32630]);
    assert.deepEqual(db.prepare('SELECT table_name, data_type FROM gpkg_contents ORDER BY table_name').all().map((r) => `${r.table_name}:${r.data_type}`), ['layer_styles:attributes', 'lines:features', 'ortho:tiles', 'samples:attributes']);
    assert.deepEqual({ ...db.prepare('SELECT min_x, max_y FROM gpkg_contents WHERE table_name = ?').get('lines') }, { min_x: 530000, max_y: 180040 });
    assert.deepEqual(db.prepare('SELECT zoom_level z, matrix_width w, pixel_x_size p FROM gpkg_tile_matrix ORDER BY z').all().map((r) => [r.z, r.w, r.p]), [[0, 1, 0.5], [1, 2, 0.25]]);
    const blob = new Uint8Array(db.prepare('SELECT geom FROM lines').get().geom);
    assert.deepEqual([...blob.subarray(0, 4)], [0x47, 0x50, 0, 3]); // 'GP', version 0, little-endian with an XY envelope
    assert.equal(new DataView(blob.buffer).getInt32(4, true), 27700);
    assert.equal(new DataView(blob.buffer).getUint32(41, true), 1002); // LineString Z
    assert.equal(db.prepare('SELECT seq FROM sqlite_sequence WHERE name = ?').get('samples').seq, 2);
  } finally { done(); }
  assert.equal(geomBlob('POINT', [1, 2], 4326, false).blob.length, 8 + 21);
});
