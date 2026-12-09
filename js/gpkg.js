// GeoPackage (OGC 12-128r18, version 1.2) writer: feature tables, attribute tables, raster tile
// pyramids (PNG/JPEG tiles in any projected system) and QGIS default styles (layer_styles), in one
// SQLite file that QGIS, ArcGIS, GDAL and others open directly.
import { SqliteWriter } from './sqlite.js';
import { wktFor } from './proj.js';

const q = (s) => `"${String(s).replace(/"/g, '""')}"`;
const now = () => new Date().toISOString().replace(/\.\d+Z$/, '.000Z');

/** GeoPackage geometry blob: header (with the X/Y envelope) + little-endian ISO WKB. */
export function geomBlob(type, coords, srsId, hasZ) {
  const dim = hasZ ? 3 : 2;
  const parts = [];
  let size = 0;
  const env = [Infinity, -Infinity, Infinity, -Infinity];
  const u8 = (v) => { parts.push(['u8', v]); size += 1; };
  const u32 = (v) => { parts.push(['u32', v]); size += 4; };
  const pt = (p) => {
    env[0] = Math.min(env[0], p[0]); env[1] = Math.max(env[1], p[0]); env[2] = Math.min(env[2], p[1]); env[3] = Math.max(env[3], p[1]);
    for (let k = 0; k < dim; k++) { parts.push(['f64', p[k] ?? 0]); size += 8; }
  };
  const code = { POINT: 1, LINESTRING: 2, POLYGON: 3, MULTIPOINT: 4, MULTILINESTRING: 5, MULTIPOLYGON: 6 }[type] + (hasZ ? 1000 : 0);
  const sub = (t, c) => {
    u8(1); u32({ POINT: 1, LINESTRING: 2, POLYGON: 3 }[t] + (hasZ ? 1000 : 0));
    if (t === 'POINT') pt(c);
    else if (t === 'LINESTRING') { u32(c.length); c.forEach(pt); }
    else { u32(c.length); for (const ring of c) { u32(ring.length); ring.forEach(pt); } }
  };
  if (type.startsWith('MULTI')) { u8(1); u32(code); u32(coords.length); for (const c of coords) sub(type.slice(5), c); }
  else sub(type, coords);
  const withEnv = type !== 'POINT';
  const head = 8 + (withEnv ? 32 : 0);
  const out = new Uint8Array(head + size), dv = new DataView(out.buffer);
  out[0] = 0x47; out[1] = 0x50; out[2] = 0; out[3] = 1 | (withEnv ? 1 << 1 : 0);
  dv.setInt32(4, srsId, true);
  if (withEnv) env.forEach((v, k) => dv.setFloat64(8 + 8 * k, v, true));
  let o = head;
  for (const [t, v] of parts) {
    if (t === 'u8') out[o++] = v;
    else if (t === 'u32') { dv.setUint32(o, v, true); o += 4; }
    else { dv.setFloat64(o, v, true); o += 8; }
  }
  return { blob: out, env };
}

const SQL = {
  srs: 'CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER NOT NULL PRIMARY KEY, organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL, definition TEXT NOT NULL, description TEXT)',
  contents: "CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL, identifier TEXT UNIQUE, description TEXT DEFAULT '', last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER, CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id))",
  geom: 'CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL, geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL, CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name), CONSTRAINT uk_gc_table_name UNIQUE (table_name), CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name), CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys (srs_id))',
  tms: 'CREATE TABLE gpkg_tile_matrix_set (table_name TEXT NOT NULL PRIMARY KEY, srs_id INTEGER NOT NULL, min_x DOUBLE NOT NULL, min_y DOUBLE NOT NULL, max_x DOUBLE NOT NULL, max_y DOUBLE NOT NULL, CONSTRAINT fk_gtms_table_name FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name), CONSTRAINT fk_gtms_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys (srs_id))',
  tm: 'CREATE TABLE gpkg_tile_matrix (table_name TEXT NOT NULL, zoom_level INTEGER NOT NULL, matrix_width INTEGER NOT NULL, matrix_height INTEGER NOT NULL, tile_width INTEGER NOT NULL, tile_height INTEGER NOT NULL, pixel_x_size DOUBLE NOT NULL, pixel_y_size DOUBLE NOT NULL, CONSTRAINT pk_ttm PRIMARY KEY (table_name, zoom_level), CONSTRAINT fk_tmm_table_name FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name))',
  styles: 'CREATE TABLE layer_styles (id INTEGER PRIMARY KEY AUTOINCREMENT, f_table_catalog TEXT(256), f_table_schema TEXT(256), f_table_name TEXT(256), f_geometry_column TEXT(256), styleName TEXT(30), styleQML TEXT, styleSLD TEXT, useAsDefault BOOLEAN, description TEXT, owner TEXT(30), ui TEXT(30), update_time DATETIME DEFAULT CURRENT_TIMESTAMP)',
};

/**
 * const g = new GeoPackage();
 * g.features('measure_lines', { type: 'LINESTRING', z: true, epsg, fields: [['name', 'TEXT'], ['length_m', 'REAL']],
 *   rows: [{ geom: coords, attrs: { name, length_m } }], identifier, description });
 * g.attributes(name, { fields, rows: [{ attrs }] }); g.tiles(name, { epsg, levels, tiles, bounds }); g.style(table, qml)
 * await g.finish() → Blob
 */
export class GeoPackage {
  constructor() {
    this.srsRows = new Map([
      [-1, ['Undefined cartesian SRS', -1, 'NONE', -1, 'undefined', 'undefined cartesian coordinate reference system']],
      [0, ['Undefined geographic SRS', 0, 'NONE', 0, 'undefined', 'undefined geographic coordinate reference system']],
    ]);
    this.useSrs(4326);
    this.contents = []; this.geomCols = []; this.tms = []; this.tm = []; this.styles = []; this.tables = []; this.seq = [];
  }
  useSrs(epsg, name = null) {
    if (this.srsRows.has(epsg)) return epsg;
    const wkt = wktFor(epsg);
    if (!wkt) throw new Error(`No definition for EPSG:${epsg}`);
    this.srsRows.set(epsg, [name || /^[A-Z]+\["([^"]+)"/.exec(wkt)[1], epsg, 'EPSG', epsg, wkt, null]);
    return epsg;
  }
  fieldsSql(fields) { return fields.map(([n, t]) => `, ${q(n)} ${t}`).join(''); }
  values(fields, attrs) { return fields.map(([n, t]) => { const v = attrs?.[n]; return v == null || (typeof v === 'number' && !Number.isFinite(v)) ? null : t === 'INTEGER' && typeof v === 'boolean' ? (v ? 1 : 0) : v; }); }
  realCols(fields, offset) { return fields.map(([, t], i) => (/REAL|DOUBLE|FLOAT/.test(t) ? i + offset : -1)).filter((i) => i >= 0); }

  features(name, { type, z = false, epsg, fields = [], rows = [], identifier = name, description = '' }) {
    this.useSrs(epsg);
    const env = [Infinity, Infinity, -Infinity, -Infinity];
    const data = rows.map((r, i) => {
      const g = r.geom ? geomBlob(type, r.geom, epsg, z) : null;
      if (g) { env[0] = Math.min(env[0], g.env[0]); env[2] = Math.max(env[2], g.env[1]); env[1] = Math.min(env[1], g.env[2]); env[3] = Math.max(env[3], g.env[3]); }
      return [i + 1, g?.blob ?? null, ...this.values(fields, r.attrs)];
    });
    const sql = `CREATE TABLE ${q(name)} ("fid" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, "geom" ${type}${this.fieldsSql(fields)})`;
    this.tables.push([name, sql, data, { rowid: 0, real: this.realCols(fields, 2) }]);
    this.seq.push([name, rows.length]);
    const has = rows.length && Number.isFinite(env[0]);
    this.contents.push([name, 'features', identifier, description, now(), has ? env[0] : null, has ? env[1] : null, has ? env[2] : null, has ? env[3] : null, epsg]);
    this.geomCols.push([name, 'geom', type, epsg, z ? 1 : 0, 0]);
    return this;
  }

  attributes(name, { fields = [], rows = [], identifier = name, description = '' }) {
    const data = rows.map((r, i) => [i + 1, ...this.values(fields, r.attrs)]);
    const sql = `CREATE TABLE ${q(name)} ("fid" INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL${this.fieldsSql(fields)})`;
    this.tables.push([name, sql, data, { rowid: 0, real: this.realCols(fields, 1) }]);
    this.seq.push([name, rows.length]);
    this.contents.push([name, 'attributes', identifier, description, now(), null, null, null, null, null]);
    return this;
  }

  /**
   * Raster tiles. The tile matrix set starts at (x0, y1), its top left, and is cols × rows tiles at
   * the coarsest level, zoom 0 (res0 units per pixel); each zoom halves the pixel and doubles the tiles.
   * zooms: the zoom levels present; tiles: [{ zoom, col, row, data: Uint8Array (PNG or JPEG) }];
   * bounds: [minx, miny, maxx, maxy] of the data.
   */
  tiles(name, { epsg, x0, y1, cols, rows, res0, zooms, tiles, bounds, identifier = name, description = '', size = 256 }) {
    this.useSrs(epsg);
    this.tms.push([name, epsg, x0, y1 - rows * size * res0, x0 + cols * size * res0, y1]);
    for (const z of zooms) this.tm.push([name, z, cols * 2 ** z, rows * 2 ** z, size, size, res0 / 2 ** z, res0 / 2 ** z]);
    const data = tiles.map((t, i) => [i + 1, t.zoom, t.col, t.row, t.data]);
    const sql = `CREATE TABLE ${q(name)} (id INTEGER PRIMARY KEY AUTOINCREMENT, zoom_level INTEGER NOT NULL, tile_column INTEGER NOT NULL, tile_row INTEGER NOT NULL, tile_data BLOB NOT NULL, UNIQUE (zoom_level, tile_column, tile_row))`;
    this.tables.push([name, sql, data, { rowid: 0, indexes: [[1, 2, 3]] }]);
    this.seq.push([name, tiles.length]);
    this.contents.push([name, 'tiles', identifier, description, now(), ...bounds, epsg]);
    return this;
  }

  /** A QGIS default style for a table (QML text). */
  style(table, qml, name = table, geomColumn = 'geom') {
    this.styles.push([this.styles.length + 1, '', '', table, geomColumn, name, qml, '', 1, 'OrthoMapper', '', null, now()]);
    return this;
  }

  finish() {
    const w = new SqliteWriter({ applicationId: 0x47504b47, userVersion: 10200 });
    w.table('gpkg_spatial_ref_sys', SQL.srs, [...this.srsRows.values()], { rowid: 1 });
    if (this.styles.length) {
      this.contents.push(['layer_styles', 'attributes', 'layer_styles', '', now(), null, null, null, null, null]);
      this.seq.push(['layer_styles', this.styles.length]);
    }
    w.table('gpkg_contents', SQL.contents, this.contents, { indexes: [[0], [2]], real: [5, 6, 7, 8] });
    w.table('gpkg_geometry_columns', SQL.geom, this.geomCols, { indexes: [[0, 1], [0]] });
    w.table('gpkg_tile_matrix_set', SQL.tms, this.tms, { indexes: [[0]], real: [2, 3, 4, 5] });
    w.table('gpkg_tile_matrix', SQL.tm, this.tm, { indexes: [[0, 1]], real: [6, 7] });
    for (const [name, sql, rows, opts] of this.tables) w.table(name, sql, rows, opts);
    if (this.styles.length) w.table('layer_styles', SQL.styles, this.styles, { rowid: 0 });
    w.table('sqlite_sequence', 'CREATE TABLE sqlite_sequence(name,seq)', this.seq);
    return w.finish();
  }
}
