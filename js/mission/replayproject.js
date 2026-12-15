// The flight that took a project's photos, replayed in the flight simulator (sim3d.js) over what
// was made from them: its map, its full 3D model or its Gaussian splats. Each photo is where the
// alignment put it (else where its GPS said), turned as its camera was, at the time it was taken;
// photos minutes apart are separate flights (batteries).
import { LocalFrame } from '../geo.js';
import { yprFromRotation } from '../camera.js';
import { flownMissions } from './flightsim.js';
import { DRONES } from './drones.js';

/** The photos as shots for flownMissions: [{ t, lat, lon, z, yaw, pitch, name }]. */
export function projectShots(project) {
  const ds = project?.ds;
  if (!ds?.frame) return [];
  const f = ds.frame, F = new LocalFrame(f.lat0, f.lon0, f.h0 || 0), out = [];
  for (const im of ds.images) {
    if (!im.enabled || !im.C0) continue;
    const C = im.aligned && im.C ? im.C : im.C0;
    const a = im.aligned && im.R ? yprFromRotation(im.R) : im.ypr0 || { yaw: 0, pitch: -90 };
    const g = F.toGeodetic(C[0], C[1], 0);
    out.push({ t: Number.isFinite(im.meta?.time) ? im.meta.time : null, lat: g[0], lon: g[1], z: C[2], yaw: a.yaw, pitch: Math.max(-90, Math.min(30, a.pitch)), name: im.name, aligned: !!im.aligned });
  }
  return out;
}

/** The camera these photos were taken with, as a drone profile for the simulator (its view's width). */
export function photoDrone(project) {
  const ds = project.ds, cams = Object.values(ds.cameras || {}).sort((a, b) => (b.count || 0) - (a.count || 0)), K = cams[0]?.K;
  const meta = ds.images.find((im) => im.enabled && im.meta)?.meta || {};
  // (speeds and battery: a small drone's; the view: this camera's)
  const known = DRONES.mini5pro;
  const hfov = K ? 2 * Math.atan(K.w / 2 / K.f) : known.hfov, vfov = K ? 2 * Math.atan(K.h / 2 / K.f) : known.vfov;
  return { ...known, name: `${[meta.make, meta.model].filter(Boolean).join(' ') || 'This camera'} (the photos')`, hfov: Math.max(hfov, vfov), vfov: Math.min(hfov, vfov) };
}

/**
 * Open the simulator on this project's flight. opts: { toast, mine ('map' | 'model' | 'splats':
 * what to show first, when made), splat (the splats' key to show, when made) }. Returns the simulator, or null (said in a toast).
 */
export async function replayProject(project, { toast = () => {}, mine = 'map', splat = null } = {}) {
  if (project?.scan) { toast('A phone scan has no place on the map: its flight cannot be shown over the ground.'); return null; }
  const shots = projectShots(project);
  if (shots.length < 2) { toast('Load photos with positions first: the flight is drawn from them.'); return null; }
  const missions = flownMissions(shots, { name: 'Flight' });
  for (const m of missions) m.M.ownFrame = true;
  const { openSim } = await import('./sim3d.js');
  const { projectSite } = await import('./site.js');
  document.body.classList.add('v3-open');
  const drones = { photos: photoDrone(project), ...DRONES };
  const site = async (bbox) => (project.recon ? projectSite(project, { maxSide: Math.min(innerWidth, innerHeight) < 600 ? 2048 : 4096, near: bbox, splat }) : null);
  const sim = await openSim({ missions, drones, droneKey: 'photos', home: null, battery: drones.photos.battery, toast, site, start: 0, mine });
  if (sim) window.omSim = sim; // (for tests)
  return sim;
}
