// A brief for an AI assistant: everything the app knows about the flight and the ground control
// points, with the task (find the coordinate system, convert the points properly, hand back a file the
// app reads). The person pastes it into an AI chat with their survey files. Pure (no DOM).
import { gcpAgreement, compass } from './gcp.js';

const f = (v, d = 2) => (v == null || !Number.isFinite(v) ? '' : v.toFixed(d));
const med = (a) => { const b = a.filter(Number.isFinite).sort((x, y) => x - y); return b.length ? b[Math.floor(b.length / 2)] : null; };
const cm = (v) => (v == null ? '–' : `${(v * 100).toFixed(1)} cm`);
const m2 = (v) => (Math.abs(v) < 1 ? `${(v * 100).toFixed(1)} cm` : `${v.toFixed(2)} m`);
const csvCell = (v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
const fence = (text) => { const t = String(text); let q = '```'; while (t.includes(q)) q += '`'; return `${q}\n${t.replace(/\n$/, '')}\n${q}`; };

/** What the app's own conversion of a coordinate system does, when it is not exact. */
export function conversionNote(epsg) {
  if (epsg === 27700) return 'British National Grid is converted with the 7-parameter Helmert formula, good to a few metres (up to about 5 m). The official OSTN15 grid is not built in, so for centimetre work give the points as latitude/longitude converted with OSTN15.';
  const grs80 = [[25828, 25838], [26901, 26923], [6330, 6348], [28348, 28358], [7846, 7859]].some(([a, b]) => epsg >= a && epsg <= b) || [2193, 2157, 3006, 4258, 4269, 4283, 7844, 4167, 4617, 6318].includes(epsg);
  if (grs80) return 'This system is taken to be the same as WGS 84 (they differ by up to a metre or two as the continents move). That is right when the drone\'s RTK positions are in the same system, as they are with corrections from a national network; otherwise the map ends up in this system rather than WGS 84.';
  return null;
}

/** Coordinate systems the app converts itself. */
export const APP_SYSTEMS = [
  'Latitude/longitude in degrees (EPSG:4326 and other geographic codes such as 4258 ETRS89, 4269 NAD83, 4283 GDA94, 7844 GDA2020, 4167 NZGD2000): used as given',
  'WGS 84 / UTM, any zone (EPSG:326xx north, 327xx south)',
  'ETRS89 / UTM 28N–38N (EPSG:25828–25838), NAD83 / UTM (EPSG:26901–26923), NAD83(2011) / UTM (EPSG:6330–6348), GDA94 / MGA (EPSG:28348–28358), GDA2020 / MGA (EPSG:7846–7859): taken as WGS 84',
  'NZGD2000 / NZTM (EPSG:2193), Irish Transverse Mercator (EPSG:2157), SWEREF99 TM (EPSG:3006): taken as WGS 84',
  'British National Grid (EPSG:27700): approximate (7-parameter Helmert, a few metres)',
];

/**
 * The brief, as Markdown. info: {
 *   now: Date, site: { lat, lon, width, height, utm, date, cameras, drones, photos, located, flights },
 *   positioning: { mrk, xmp, rtk: { fixed, float, single, none }, std: [lon, lat, hgt] (m), absAlt, relAlt, logs: [names] },
 *   photos: [{ name, time, lat, lon, absAlt, relAlt, rtk }],
 *   gcp: null | { fileName, text, format, order, crs: { name, epsg, guessed, distance }, warnings,
 *                 points: [{ name, a, b, c, lat, lon, h, nearest, marks, check }] },
 *   result: null | { stale, rtkShare, gcp: recon.gcp } }
 */
export function gcpBrief(info) {
  const { site, positioning: P, photos, gcp, result } = info;
  const L = [];
  const rtkFixed = P.rtk.fixed || 0, located = site.located || 0;
  const rtk = located && rtkFixed / located >= 0.5;
  L.push('# Drone survey: ground control point coordinates for OrthoMapper', '');
  L.push(`I am making a map from drone photos in OrthoMapper, a browser app. I have ${gcp ? 'ground control points (GCPs) surveyed on site' : 'surveyed ground control points (GCPs)'} and I am attaching my survey files. Please help me get the GCP coordinates into a file the app can use accurately. Below is everything the app knows about the flight${gcp ? ' and how it read my GCP file' : ''}.`, '');
  L.push(`*Written by OrthoMapper on ${info.now.toISOString().slice(0, 10)}.*`, '');

  L.push('## What I need from you', '');
  L.push('1. **Find the coordinate system of the GCPs**, horizontal and vertical, with EPSG codes where they exist. Use, in this order: what the attached files say (file headers, the survey report, the GNSS receiver or controller job settings, the base station or NTRIP/CORS network used, any site calibration or localisation); then the site location below; then the checks below. If it is not certain, list the candidates, say which fits best and why, and ask me before going on.');
  L.push(`2. **Find what the drone's positions are referenced to.** ${rtk ? 'The photos are RTK-fixed (see *Positioning*), so their positions are in the frame of the RTK correction source: a national network gives its national frame (for example ETRS89 in Europe including Great Britain, GDA2020 in Australia, NAD83(2011) or NAD83(CSRS) in North America, NZGD2000 in New Zealand); a base station set up on a known coordinate gives that coordinate\'s frame; a base on an unknown point averages its own position, which can be a metre or more out. Ask me if the files do not say.' : 'The photos are not RTK-fixed, so their positions are ordinary GPS (WGS 84), good to a few metres: the GCPs will correct that.'}`);
  L.push(`3. **Convert every GCP** to latitude/longitude ${rtk ? 'in the same frame as the drone\'s RTK positions' : 'in the survey\'s own geographic frame (for example ETRS89 latitude/longitude for a survey on British National Grid or a European grid)'}, using the official transformation for the system (for example OSTN15 for British National Grid eastings/northings, not the approximate 7-parameter Helmert; the national grid files elsewhere), at full precision (8–9 decimal places). Keep all heights in one height system and say which (above sea level in a named vertical datum, or above the ellipsoid). Do not add a plate-motion (epoch) transformation to WGS 84 unless the drone's positions are in WGS 84 / ITRF.`);
  L.push(`4. **Check the result** against the photo positions below: the GCPs should lie inside or just around the area the photos cover (the camera positions are above it).${result?.gcp?.before?.length && rtk ? ' The section *How well the GCPs agreed with the photos* compares the survey with where the RTK photos put the targets: explain any shift listed there. After a correct conversion the two should agree to a few centimetres, or within the lens allowance given there (an allowance the same at every point, not a reason to adjust the coordinates).' : ''}`);
  L.push('5. **Give me back** the file described below (as a file to download, or a code block I can copy), and a short note: the source system (EPSG), the transformation used and its accuracy, the height system, and anything you are unsure of.', '');

  L.push('## The file to give back', '');
  L.push('CSV, UTF-8, comma separated, one point per line, with this header:', '');
  L.push(fence('name,lat,lon,height,type'), '');
  L.push('- `name`: the point\'s name exactly as in the survey (the app keeps the marks I made in the photos by name).');
  L.push('- `lat`, `lon`: decimal degrees, latitude first, south and west negative, 8–9 decimal places.');
  L.push('- `height`: metres, all in the same height system.');
  L.push('- `type`: `control` or `check` (check points are only used to measure accuracy). Optional.');
  L.push('- Lines starting with `#` are ignored: put a note of the systems at the top, for example `# ETRS89 latitude/longitude (EPSG:4258); heights ODN (EPSG:5701); from British National Grid via OSTN15/OSGM15`.', '');
  L.push('OrthoMapper uses latitude/longitude as given, so the accuracy of the map depends on this conversion.', '');

  L.push('## Site', '');
  L.push(`- Location: ${f(site.lat, 6)}, ${f(site.lon, 6)} (latitude, longitude: the middle of the photo positions)`);
  L.push(`- Area flown: about ${Math.round(site.width)} m east–west by ${Math.round(site.height)} m north–south (camera positions)`);
  if (site.utm) L.push(`- UTM zone: ${site.utm}`);
  L.push(`- Date: ${site.date || 'unknown'}`);
  L.push(`- Drone and camera: ${[...new Set([...(site.drones || []), ...(site.cameras || [])])].join(', ') || 'unknown'}`);
  L.push(`- Photos: ${site.photos} (${located} with a position)${site.flights > 1 ? `, in ${site.flights} flights` : ''}`, '');

  L.push('## Positioning (where the photo positions come from)', '');
  L.push(`- Positions from: ${[P.mrk ? `${P.mrk} photos from .MRK files (RTK/PPK timestamps)` : '', P.xmp ? `${P.xmp} photos from the photo metadata (DJI XMP or EXIF)` : ''].filter(Boolean).join('; ') || 'photo metadata'}`);
  L.push(`- RTK status: fixed ${rtkFixed}, float ${P.rtk.float || 0}, single/none ${(P.rtk.single || 0) + (P.rtk.none || 0)}${P.rtk.unknown ? `, not recorded ${P.rtk.unknown}` : ''} (DJI RtkFlag 50 = fixed, 34 = float, 16 = single)`);
  if (P.std && P.std.some(Number.isFinite)) L.push(`- RTK standard deviation recorded in the photos (median): longitude ${cm(P.std[0])}, latitude ${cm(P.std[1])}, height ${cm(P.std[2])}`);
  if (Number.isFinite(P.absAlt)) L.push(`- Recorded altitude (DJI AbsoluteAltitude / GPS altitude, median): ${f(P.absAlt, 2)} m${Number.isFinite(P.relAlt) ? `; height above the take-off point (median): ${f(P.relAlt, 1)} m` : ''}. DJI drones usually record ellipsoidal height when RTK-fixed, and a GPS or barometric height roughly above sea level otherwise: treat this as a hint, not a fact.`);
  if (P.logs?.length) L.push(`- Flight logs loaded: ${P.logs.join(', ')}`);
  L.push('');

  if (gcp) {
    L.push('## The GCP file as the app read it', '');
    L.push(`- File: ${gcp.fileName || 'unnamed'} (${gcp.format === 'odm' ? 'an OpenDroneMap gcp_list.txt' : 'a table'})`);
    const axes = { latlon: 'latitude, longitude', lonlat: 'longitude, latitude', en: 'easting, northing', ne: 'northing, easting' }[gcp.order] || 'unknown';
    L.push(`- Coordinate system the app used: ${gcp.crs.name}${gcp.crs.guessed ? ' — not named in the file, so the app tried latitude/longitude, the photos\' UTM zone and British National Grid (both axis orders) and took the one that put the points nearest the photos' : gcp.override ? ' (chosen by me in the app)' : ' (named in the file)'}; axis order ${axes}; the points are a median ${gcp.crs.distance < 1000 ? `${Math.round(gcp.crs.distance)} m` : `${(gcp.crs.distance / 1000).toFixed(1)} km`} from the middle of the photos.`);
    const note = conversionNote(gcp.crs.epsg);
    if (note) L.push(`- How the app converts it: ${note}`);
    for (const w of gcp.warnings || []) L.push(`- Reading the file: ${w}`);
    L.push('', 'Each point as read (file values, then the latitude/longitude the app worked out, and how far it is from the nearest camera position):', '');
    const rows = [['name', 'file_1', 'file_2', 'file_3', 'lat_app', 'lon_app', 'height', 'nearest_photo_m', 'photos_marked', 'type']];
    for (const p of gcp.points) rows.push([p.name, p.a, p.b, p.c, f(p.lat, 9), f(p.lon, 9), f(p.h, 3), f(p.nearest, 1), p.marks, p.check ? 'check' : 'control']);
    L.push(fence(rows.map((r) => r.map(csvCell).join(',')).join('\n')), '');
    const lines = String(gcp.text || '').split(/\r?\n/);
    L.push(`The file as loaded${lines.length > 300 ? ' (first 300 lines)' : ''}:`, '');
    L.push(fence(lines.slice(0, 300).join('\n')), '');
  } else {
    L.push('## GCPs', '', 'No GCP file is loaded in the app yet: please make the file from the survey files I attach.', '');
  }

  L.push('## How well the GCPs agreed with the photos', '');
  const G = result?.gcp;
  if (!gcp) L.push('Not measured yet (no GCPs loaded).', '');
  else if (!G || result.stale) L.push(`Not measured yet: ${G && result.stale ? 'the points or marks changed since the last build' : 'no map has been built with the points marked'}. (After marking each target in a few photos and building, the app compares the survey with where the photos put the targets.)`, '');
  else {
    const A = gcpAgreement(G.before, result.rtkShare, G.geom);
    if (A) {
      L.push(`Before the GCPs were used, the photos were placed by ${A.rtk ? 'their RTK positions' : 'their GPS positions'}, and the marks I made put the targets at these positions. Difference, survey minus photos:`, '');
      L.push(`- Average: ${m2(Math.hypot(A.shift[0], A.shift[1]))} ${compass(A.shift[0], A.shift[1])} (east ${m2(A.shift[0])}, north ${m2(A.shift[1])}), height ${m2(A.shift[2])}`);
      L.push(`- Spread point to point about that average: ${m2(A.spread.xy)} horizontal, ${m2(A.spread.z)} vertical${A.n > 1 ? `; furthest out: ${A.worst.name}` : ''}`);
      if (A.scalePpm != null) L.push(`- Scale and turn of the survey against the photos (horizontal): ${A.scalePpm >= 0 ? '+' : ''}${A.scalePpm.toFixed(0)} ppm (positive: the survey puts the points further apart), ${A.turnDeg.toFixed(3)}° anticlockwise (points up to ${Math.round(A.size)} m from their middle; ${A.scaleSure || A.turnSure ? 'larger than the point-to-point differences explain' : 'within what the point-to-point differences explain, so not meaningful'}${A.lens.ppm ? `; the lens alone can account for up to about ${Math.round(A.lens.ppm)} ppm` : ''})`);
      if (A.agl) L.push(`- Flying height about ${Math.round(A.agl)} m above the targets; lens ${G.geom?.calibrated ? 'from the DJI factory calibration' : 'worked out from the photos'}. Straight-down photos of flat ground can't pin a lens exactly, so before the GCPs are used the photos' ground can be off by up to about ${m2(A.lens.xy)} sideways and ${m2(A.lens.z)} in height on that account alone, the same at every point.`);
      for (const n of A.notes) L.push(`- App's reading: ${n.text}`);
      L.push('', 'Per point (survey minus photos, metres, east / north / up):', '');
      const rows = [['name', 'type', 'east', 'north', 'up']];
      for (const p of G.before) rows.push([p.name, p.check ? 'check' : 'control', f(-p.d[0], 3), f(-p.d[1], 3), f(-p.d[2], 3)]);
      L.push(fence(rows.map((r) => r.map(csvCell).join(',')).join('\n')), '');
    }
    if (G.transform) L.push(`The app then moved the photos onto the control points: ${m2(Math.hypot(G.transform.shift[0], G.transform.shift[1]))} sideways, ${m2(G.transform.shift[2])} up/down${G.transform.kind === 'similarity' ? `, turned ${G.transform.angle.toFixed(3)}°, scale ${((G.transform.scale - 1) * 1e6).toFixed(0)} ppm` : ''}.`);
    if (G.control?.n) L.push(`After the final adjustment: control points ${cm(G.control.xy)} horizontal, ${cm(G.control.z)} vertical (RMS of ${G.control.n})${G.check?.n ? `; check points ${cm(G.check.xy)} / ${cm(G.check.z)} (RMS of ${G.check.n})` : ''}.`);
    L.push('');
  }

  L.push('## Coordinate systems OrthoMapper converts itself', '');
  for (const s of APP_SYSTEMS) L.push(`- ${s}`);
  L.push('', 'Latitude/longitude is the safest input: the app uses it as given.', '');

  L.push('## Photo positions', '');
  const step = Math.max(1, Math.ceil(photos.length / 600));
  L.push(`As recorded by the drone${step > 1 ? ` (every ${step}th of ${photos.length} photos)` : ''}. rtk: DJI RtkFlag (50 fixed, 34 float, 16 single, blank not recorded).`, '');
  const rows = [['name', 'time_utc', 'lat', 'lon', 'altitude_m', 'above_takeoff_m', 'rtk']];
  photos.forEach((p, i) => { if (i % step === 0) rows.push([p.name, p.time ? new Date(p.time).toISOString().replace('.000Z', 'Z') : '', f(p.lat, 9), f(p.lon, 9), f(p.absAlt, 3), f(p.relAlt, 2), p.rtk ?? '']); });
  L.push(fence(rows.map((r) => r.map(csvCell).join(',')).join('\n')), '');
  return L.join('\n');
}
