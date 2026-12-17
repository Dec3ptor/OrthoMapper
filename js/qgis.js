// QGIS project (.qgs) for the survey package: the layers of the GeoPackage and the elevation GeoTIFF,
// styled and labelled, and an A3 plan layout (map with grid, north arrow, scale bar, legend, title
// block) to print as it is or to replace with your own layout template.
import { wktFor, projectionFor } from './proj.js';

const esc = (s) => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const attrs = (a) => Object.entries(a).filter(([, v]) => v != null).map(([k, v]) => ` ${k}="${esc(v)}"`).join('');
const el = (tag, a = {}, ...kids) => (kids.length ? `<${tag}${attrs(a)}>${kids.join('')}</${tag}>` : `<${tag}${attrs(a)}/>`);
const txt = (tag, v) => `<${tag}>${esc(v)}</${tag}>`;
const opt = (o) => el('Option', { type: 'Map' }, ...Object.entries(o).map(([k, v]) => el('Option', { name: k, type: 'QString', value: String(v) })));
const rgba = (hex, a = 1) => { const n = parseInt(hex.slice(1), 16); return `${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${Math.round(a * 255)}`; };
let uid = 0;
const newId = (name) => `${name.replace(/\W+/g, '_')}_${(++uid).toString(16).padStart(8, '0')}_0000_4000_8000_${Date.now().toString(16).padStart(12, '0').slice(-12)}`;
const uuid = () => `{${[8, 4, 4, 4, 12].map((n) => Array.from({ length: n }, () => '0123456789abcdef'[Math.floor(Math.random() * 16)]).join('')).join('-')}}`;

// ---------------- symbols ----------------
export function lineLayer({ color = '#000000', width = 0.3, dash = null, alpha = 1 } = {}) {
  return el('layer', { class: 'SimpleLine', enabled: 1, locked: 0, pass: 0 }, opt({
    line_color: rgba(color, alpha), line_width: width, line_width_unit: 'MM', line_style: 'solid', capstyle: 'round', joinstyle: 'round',
    use_custom_dash: dash ? 1 : 0, customdash: dash || '5;2', customdash_unit: 'MM', offset: 0, offset_unit: 'MM',
  }));
}
export function fillLayer({ color = '#ffffff', alpha = 1, outline = '#000000', width = 0.3, noOutline = false, noFill = false } = {}) {
  return el('layer', { class: 'SimpleFill', enabled: 1, locked: 0, pass: 0 }, opt({
    color: rgba(color, alpha), style: noFill ? 'no' : 'solid', outline_color: rgba(outline), outline_style: noOutline ? 'no' : 'solid', outline_width: width, outline_width_unit: 'MM', joinstyle: 'round',
  }));
}
export function markerLayer({ shape = 'circle', size = 2.5, color = '#ffffff', outline = '#000000', width = 0.4 } = {}) {
  return el('layer', { class: 'SimpleMarker', enabled: 1, locked: 0, pass: 0 }, opt({
    name: shape, size, size_unit: 'MM', color: rgba(color), outline_color: rgba(outline), outline_style: 'solid', outline_width: width, outline_width_unit: 'MM', angle: 0, scale_method: 'diameter', joinstyle: 'miter',
  }));
}
const symbol = (type, name, layers, alpha = 1) => el('symbol', { type, name, alpha, clip_to_extent: 1, force_rhr: 0 }, ...layers);

// ---------------- renderers ----------------
export const singleSymbol = (type, layers) => el('renderer-v2', { type: 'singleSymbol', symbollevels: 0, forceraster: 0, enableorderby: 0 }, el('symbols', {}, symbol(type, '0', layers)));
/** Categories: [{ value, label, layers }] on an attribute. */
export function categorized(type, attr, cats) {
  return el('renderer-v2', { type: 'categorizedSymbol', attr, symbollevels: 0, forceraster: 0, enableorderby: 0 },
    el('categories', {}, ...cats.map((c, i) => el('category', { value: c.value, label: c.label, symbol: String(i), render: 'true' }))),
    el('symbols', {}, ...cats.map((c, i) => symbol(type, String(i), c.layers))));
}
/** Rules: [{ filter, label, layers }]. */
export function ruleBased(type, rules) {
  return el('renderer-v2', { type: 'RuleRenderer', symbollevels: 0, forceraster: 0, enableorderby: 0 },
    el('rules', { key: uuid() }, ...rules.map((r, i) => el('rule', { key: uuid(), filter: r.filter, label: r.label, symbol: String(i) }))),
    el('symbols', {}, ...rules.map((r, i) => symbol(type, String(i), r.layers))));
}

// ---------------- labels ----------------
/**
 * Simple labelling. expr: a QGIS expression; placement: 'line' | 'point' | 'polygon'; size in points.
 */
export function labels(expr, { placement = 'point', size = 8, bold = false, color = '#000000', buffer = '#ffffff', scaleMax = 0, dist = 1.2 } = {}) {
  const place = { line: { placement: 2, placementFlags: 10 }, point: { placement: 6, placementFlags: 10, predefinedPositionOrder: 'TR,TL,BR,BL,R,L,TSR,BSR', dist }, polygon: { placement: 1, placementFlags: 10, centroidInside: 1 } }[placement];
  return el('labeling', { type: 'simple' }, el('settings', { calloutType: 'simple' },
    el('text-style', { fieldName: expr, isExpression: 1, fontFamily: 'Arial', fontSize: size, fontSizeUnit: 'Point', fontWeight: bold ? 75 : 50, textColor: rgba(color), textOpacity: 1, multilineHeight: 1, namedStyle: bold ? 'Bold' : 'Regular' },
      el('families'),
      el('text-buffer', { bufferDraw: buffer ? 1 : 0, bufferSize: 0.8, bufferSizeUnits: 'MM', bufferColor: rgba(buffer || '#ffffff'), bufferNoFill: 1, bufferJoinStyle: 128, bufferOpacity: 1 }),
      el('text-mask', { maskEnabled: 0 }), el('background', { shapeDraw: 0 }), el('shadow', { shadowDraw: 0 }), el('substitutions')),
    el('text-format', { wrapChar: '', multilineAlign: 3, autoWrapLength: 0, useMaxLineLengthForAutoWrap: 1, formatNumbers: 0, decimals: 3, plussign: 0 }),
    el('placement', { ...place, distUnits: 'MM', offsetUnits: 'MM', repeatDistance: 0, priority: 5, overlapHandling: 'PreventOverlap', layerType: 'UnknownGeometry', lineAnchorPercent: 0.5, lineAnchorType: 0, quadOffset: 4, rotationAngle: 0, preserveRotation: 1 }),
    el('rendering', { drawLabels: 1, obstacle: 1, obstacleType: 1, obstacleFactor: 1, upsidedownLabels: 0, mergeLines: 0, labelPerPart: 0, limitNumLabels: 0, maxNumLabels: 2000, scaleVisibility: scaleMax ? 1 : 0, scaleMin: 0, scaleMax, fontLimitPixelSize: 0, zIndex: 0, unplacedVisibility: 0 }),
    el('dd_properties', {}, el('Option', { type: 'Map' }, el('Option', { name: 'name', type: 'QString', value: '' }), el('Option', { name: 'properties' }), el('Option', { name: 'type', type: 'QString', value: 'collection' })))));
}

// ---------------- raster renderers ----------------
const pipe = (renderer) => el('pipe', {}, renderer, el('brightnesscontrast', { brightness: 0, contrast: 0, gamma: 1 }), el('huesaturation', { saturation: 0, grayscaleMode: 0, colorizeOn: 0, invertColors: 0 }), el('rasterresampler', { maxOversampling: 2, zoomedInResampler: 'bilinear', zoomedOutResampler: 'bilinear' }));
export const rgbPipe = (opacity = 1) => pipe(el('rasterrenderer', { type: 'multibandcolor', opacity, alphaBand: 4, redBand: 1, greenBand: 2, blueBand: 3, nodataColor: '' },
  el('rasterTransparency'), el('minMaxOrigin', {}, txt('limits', 'None'), txt('extent', 'WholeRaster'), txt('statAccuracy', 'Estimated'), txt('cumulativeCutLower', 0.02), txt('cumulativeCutUpper', 0.98), txt('stdDevFactor', 2))));
export const hillshadePipe = (opacity = 1, zfactor = 1) => pipe(el('rasterrenderer', { type: 'hillshade', opacity, alphaBand: -1, band: 1, zfactor, azimuth: 315, angle: 45, multidirection: 1, nodataColor: '' }));
/** Colour ramp for one band: stops [[value, '#rrggbb', label]]. */
export const rampPipe = (stops, opacity = 1) => pipe(el('rasterrenderer', { type: 'singlebandpseudocolor', opacity, alphaBand: -1, band: 1, classificationMin: stops[0][0], classificationMax: stops[stops.length - 1][0], nodataColor: '' },
  el('rastershader', {}, el('colorrampshader', { colorRampType: 'INTERPOLATED', classificationMode: 1, clip: 0, minimumValue: stops[0][0], maximumValue: stops[stops.length - 1][0], labelPrecision: 2 },
    ...stops.map(([v, c, l]) => el('item', { value: v, color: c, alpha: 255, label: l ?? String(v) })),
    el('rampLegendSettings', { useContinuousLegend: 1, orientation: 2, direction: 0, prefix: '', suffix: ' m', minimumLabel: '', maximumLabel: '' })))));

// ---------------- layers and project ----------------
function srsXml(epsg) {
  const p = projectionFor(epsg);
  return el('spatialrefsys', { nativeFormat: 'Wkt' }, txt('wkt', wktFor(epsg, { shift: false }) || ''), txt('proj4', ''), txt('srid', epsg), txt('authid', `EPSG:${epsg}`), txt('description', p?.fullName || p?.name || `EPSG:${epsg}`), txt('geographicflag', epsg === 4326 ? 'true' : 'false'));
}

/**
 * A layer for the project. kind: 'vector' | 'raster'. source: path relative to the project.
 * vector: { geometry: 'Point' | 'Line' | 'Polygon', wkbType, renderer, labeling }; raster: { pipe }.
 */
export function layer({ kind, name, source, provider = kind === 'vector' ? 'ogr' : 'gdal', epsg, geometry, wkbType, renderer = '', labeling = '', pipe: rp = '', opacity = 1, extent = null, visible = true, blend = 0 }) {
  const id = newId(name);
  const body = [txt('id', id), txt('datasource', source), txt('layername', name), el('srs', {}, srsXml(epsg)), el('provider', { encoding: 'UTF-8' }, provider)];
  if (extent) body.unshift(el('extent', {}, txt('xmin', extent[0]), txt('ymin', extent[1]), txt('xmax', extent[2]), txt('ymax', extent[3])));
  if (kind === 'vector') body.push(renderer, labeling, txt('blendMode', blend), txt('featureBlendMode', 0), txt('layerOpacity', opacity), el('labelOnTop'));
  else body.push(rp, txt('blendMode', blend));
  const xml = el('maplayer', kind === 'vector' ? { type: 'vector', geometry, wkbType, autoRefreshTime: 0, hasScaleBasedVisibilityFlag: 0, labelsEnabled: labeling ? 1 : 0, styleCategories: 'AllStyleCategories' } : { type: 'raster', autoRefreshTime: 0, hasScaleBasedVisibilityFlag: 0, styleCategories: 'AllStyleCategories' }, ...body);
  return { id, name, source, provider, xml, visible, qml: `<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'><qgis version="3.34.0" styleCategories="Symbology|Labeling" labelsEnabled="${labeling ? 1 : 0}">${renderer}${labeling}<blendMode>${blend}</blendMode><layerOpacity>${opacity}</layerOpacity></qgis>` };
}

/**
 * The whole project: { title, epsg, groups: [{ name, layers: [layer…], expanded }], layouts: [xml], extent, variables }.
 * Layers listed first draw on top.
 */
export function projectXml({ title, epsg, groups, layouts = [], extent, variables = {} }) {
  const all = groups.flatMap((g) => g.layers);
  const tree = el('layer-tree-group', {}, el('customproperties'), ...groups.map((g) => el('layer-tree-group', { name: g.name, checked: 'Qt::Checked', expanded: g.expanded === false ? 0 : 1 },
    el('customproperties'), ...g.layers.map((l) => el('layer-tree-layer', { id: l.id, name: l.name, source: l.source, providerKey: l.provider, checked: l.visible ? 'Qt::Checked' : 'Qt::Unchecked', expanded: 0 }, el('customproperties'))))));
  const vars = Object.entries(variables);
  const props = el('properties', {},
    el('Paths', {}, el('Absolute', { type: 'bool' }, 'false')),
    el('SpatialRefSys', {}, el('ProjectionsEnabled', { type: 'int' }, '1')),
    el('PAL', {}, el('PlacementEngineVersion', { type: 'int' }, '1'), el('CandidatesLinePerCM', { type: 'double' }, '5'), el('CandidatesPolygonPerCM', { type: 'double' }, '2.5')),
    el('Measure', {}, el('Ellipsoid', { type: 'QString' }, 'NONE')),
    el('Measurement', {}, el('DistanceUnits', { type: 'QString' }, 'meters'), el('AreaUnits', { type: 'QString' }, 'm2')),
    vars.length ? el('Variables', {}, el('variableNames', { type: 'QStringList' }, ...vars.map(([k]) => txt('value', k))), el('variableValues', { type: 'QStringList' }, ...vars.map(([, v]) => txt('value', v)))) : '');
  const view = extent ? el('ProjectViewSettings', { UseProjectScales: 0, rotation: 0 }, el('DefaultViewExtent', { xmin: extent[0], ymin: extent[1], xmax: extent[2], ymax: extent[3] }, srsXml(epsg))) : '';
  return '<!DOCTYPE qgis PUBLIC \'http://mrcc.com/qgis.dtd\' \'SYSTEM\'>\n' + el('qgis', { projectname: title, version: '3.34.0-Prizren' },
    el('homePath', { path: '' }), txt('title', title), el('projectCrs', {}, srsXml(epsg)),
    tree,
    el('projectlayers', {}, ...all.map((l) => l.xml)),
    el('layerorder', {}, ...all.map((l) => el('layer', { id: l.id }))),
    props, view,
    el('Layouts', {}, ...layouts)) + '\n';
}

// ---------------- print layout ----------------
const frame = (a = {}) => ({ frame: 'false', background: 'false', visibility: 1, zValue: 1, opacity: 1, blendMode: 0, referencePoint: 0, itemRotation: 0, outlineWidthM: '0.3,mm', positionLock: 'false', excludeFromExports: 0, ...a });
const colorEls = (fr = '#000000', bg = '#ffffff') => { const c = (n, h) => { const v = parseInt(h.slice(1), 16); return el(n, { red: (v >> 16) & 255, green: (v >> 8) & 255, blue: v & 255, alpha: 255 }); }; return c('FrameColor', fr) + c('BackgroundColor', bg); };
const pos = (x, y) => `${x},${y},mm`;
const textStyle = (size, bold = false, color = '#000000') => el('text-style', { fontFamily: 'Arial', fontSize: size, fontSizeUnit: 'Point', fontWeight: bold ? 75 : 50, namedStyle: bold ? 'Bold' : 'Regular', textColor: rgba(color), textOpacity: 1, multilineHeight: 1 }, el('families'), el('text-buffer', { bufferDraw: 0 }), el('text-mask', { maskEnabled: 0 }), el('background', { shapeDraw: 0 }), el('shadow', { shadowDraw: 0 }), el('substitutions'));

/** A text box. halign: 1 left, 4 centre, 2 right (Qt flags); valign: 32 top, 128 centre. */
export function layoutLabel(text, x, y, w, h, { size = 8, bold = false, halign = 1, valign = 32, id = '', html = false } = {}) {
  const u = uuid();
  return el('LayoutItem', frame({ type: 65641, id, uuid: u, templateUuid: u, position: pos(x, y), positionOnPage: pos(x, y), size: pos(w, h).replace(',mm', ',mm'), labelText: text, halign, valign, marginX: 0.8, marginY: 0.8, htmlState: html ? 1 : 0 }), colorEls(), el('LayoutObject'), textStyle(size, bold));
}
/** A rectangle outline (or a filled box). */
export function layoutBox(x, y, w, h, { width = 0.35, fill = null } = {}) {
  const u = uuid();
  return el('LayoutItem', frame({ type: 65643, id: '', uuid: u, templateUuid: u, position: pos(x, y), positionOnPage: pos(x, y), size: pos(w, h), shapeType: 1, cornerRadiusMeasure: '0,mm' }), colorEls(), el('LayoutObject'),
    symbol('fill', '', [fillLayer({ color: fill || '#ffffff', noFill: !fill, outline: '#000000', width })]));
}
export function layoutMap(id, u, x, y, w, h, extent, grid) {
  const g = grid ? el('ComposerMapGrid', {
    name: 'Grid', uuid: uuid(), show: 1, gridStyle: 1, crossLength: 2.5, intervalX: grid, intervalY: grid, offsetX: 0, offsetY: 0, unit: 0, blendMode: 0,
    gridFrameStyle: 3, gridFrameWidth: 1.5, gridFramePenThickness: 0.3, gridFramePenColor: '0,0,0,255', gridFrameSideFlags: 15, gridFrameMargin: 0,
    showAnnotation: 1, annotationFormat: 0, annotationPrecision: 0, frameAnnotationDistance: 1, position: 3,
    leftAnnotationDisplay: 0, rightAnnotationDisplay: 0, topAnnotationDisplay: 0, bottomAnnotationDisplay: 0,
    leftAnnotationPosition: 1, rightAnnotationPosition: 1, topAnnotationPosition: 1, bottomAnnotationPosition: 1,
    leftAnnotationDirection: 1, rightAnnotationDirection: 1, topAnnotationDirection: 0, bottomAnnotationDirection: 0,
  }, el('lineStyle', {}, symbol('line', '', [lineLayer({ color: '#000000', width: 0.25 })])), el('markerStyle', {}, symbol('marker', '', [markerLayer({ shape: 'cross', size: 2 })])), textStyle(6.5)) : '';
  return el('LayoutItem', frame({ type: 65639, id, uuid: u, templateUuid: u, position: pos(x, y), positionOnPage: pos(x, y), size: pos(w, h), frame: 'true', background: 'true', keepLayerSet: 'false', drawCanvasItems: 'true', mapRotation: 0, mapFlags: 0, labelMargin: '0,mm' }),
    colorEls(), el('LayoutObject'), el('Extent', { xmin: extent[0], ymin: extent[1], xmax: extent[2], ymax: extent[3] }), el('LayerSet'), g,
    el('AtlasMap', { atlasDriven: 0, scalingMode: 2, margin: 0.1 }));
}
export function layoutScaleBar(mapUuid, x, y, units, segments) {
  const u = uuid();
  return el('LayoutItem', frame({ type: 65646, id: '', uuid: u, templateUuid: u, position: pos(x, y), positionOnPage: pos(x, y), size: pos(60, 12), mapUuid, style: 'Single Box', unitType: 'meters', unitLabel: 'm', numUnitsPerSegment: units, numSegments: segments, numSegmentsLeft: 0, numSubdivisions: 1, numMapUnitsPerScaleBarUnit: 1, segmentSizeMode: 0, height: 2.5, labelBarSpace: 2, boxContentSpace: 1, alignment: 0 }),
    colorEls(), el('LayoutObject'), textStyle(7));
}
export function layoutNorthArrow(mapUuid, x, y, size) {
  const u = uuid();
  return el('LayoutItem', frame({ type: 65640, id: '', uuid: u, templateUuid: u, position: pos(x, y), positionOnPage: pos(x, y), size: pos(size, size), file: ':/images/north_arrows/layout_default_north_arrow.svg', mapUuid, northMode: 0, northOffset: 0, pictureRotation: 0, resizeMode: 0, anchorPoint: 0, svgFillColor: '0,0,0,255', svgBorderColor: '255,255,255,255', svgBorderWidth: 0.2, mode: 1 }),
    colorEls(), el('LayoutObject'));
}
/** A legend; layers: [{ id, name, source, provider }] to list just those (else every layer in the map). */
export function layoutLegend(mapUuid, x, y, w, h, title = 'Legend', layers = null) {
  const u = uuid();
  return el('LayoutItem', frame({ type: 65642, id: '', uuid: u, templateUuid: u, position: pos(x, y), positionOnPage: pos(x, y), size: pos(w, h), map_uuid: mapUuid, title, resizeToContents: 0, symbolWidth: 6, symbolHeight: 3.5, boxSpace: 1.5, columnSpace: 2, columnCount: 1, splitLayer: 0, equalColumnWidth: 0, legendFilterByMap: 1, wrapChar: '' }),
    colorEls(), el('LayoutObject'),
    el('styles', {}, ...[['title', 11, true], ['group', 8.5, true], ['subgroup', 8, true], ['symbol', 7.5, false], ['symbolLabel', 7.5, false]].map(([n, s, b]) => el('style', { name: n, marginTop: n === 'title' ? 0 : 1.2, marginBottom: 0.5, marginLeft: 0, alignment: 1 }, textStyle(s, b)))),
    layers ? el('layer-tree-group', {}, el('customproperties'), ...layers.map((l) => el('layer-tree-layer', { id: l.id, name: l.name, source: l.source, providerKey: l.provider, checked: 'Qt::Checked', expanded: 1 }, el('customproperties')))) : '');
}
/** A layout: { name, width, height (mm, one page), items: [xml] }. */
export function layoutXml({ name, width, height, items }) {
  const u = uuid();
  return el('Layout', { name, units: 'mm', printResolution: 300, worldFileMap: '' },
    el('Snapper', { tolerance: 5, snapToGrid: 0, snapToGuides: 1, snapToItems: 1 }), el('Grid', { resUnits: 'mm', resolution: 10, offsetX: 0, offsetY: 0, offsetUnits: 'mm' }),
    el('PageCollection', {}, symbol('fill', '', [fillLayer({ color: '#ffffff', noOutline: true })]),
      el('LayoutItem', frame({ type: 65638, id: '', uuid: u, templateUuid: u, position: '0,0,mm', positionOnPage: '0,0,mm', size: pos(width, height), background: 'true' }), colorEls(), el('LayoutObject'), symbol('fill', '', [fillLayer({ color: '#ffffff', noOutline: true })])),
      el('GuideCollection', { visible: 1 })),
    ...items, el('Atlas', { enabled: 0, hideCoverage: 0, filenamePattern: "'output_'||@atlas_featurenumber", coverageLayer: '' }));
}
