// Drone/camera profiles for mission planning. Field of view from the 35 mm equivalent focal
// length on a 4:3 frame; the image's long side lies across the flight line.

const fov35 = (f35) => {
  // 4:3 frame with the same diagonal as 36×24 mm
  const d = Math.hypot(36, 24), w = d * 0.8, h = d * 0.6;
  return { hfov: 2 * Math.atan(w / 2 / f35), vfov: 2 * Math.atan(h / 2 / f35) };
};

export const DRONES = {
  mini5pro: {
    name: 'DJI Mini 5 Pro', app: 'fly', imgW: 8192, imgH: 6144, ...fov35(24), shutter: 'rolling', minInterval: 2,
    maxWaypoints: 200, maxSpeed: 12, battery: 25,
    wpml: { ns: 'http://www.uav.com/wpmz/1.0.2', drone: 68, droneSub: 0 },
    note: 'Flies DJI Fly waypoint missions (no DJI SDK, so Litchi/Dronelink cannot fly it). 50 MP mode assumed for ground resolution. ' +
      'The drone model code is taken from your placeholder KMZ when you load one, which is the safest option.',
  },
  mini4pro: {
    name: 'DJI Mini 4 Pro', app: 'fly', imgW: 8064, imgH: 6048, ...fov35(24), shutter: 'rolling', minInterval: 2,
    maxWaypoints: 200, maxSpeed: 12, battery: 25,
    wpml: { ns: 'http://www.uav.com/wpmz/1.0.2', drone: 68, droneSub: 0 },
    note: 'DJI Fly waypoint missions via the placeholder-replace method.',
  },
  m3e: {
    name: 'DJI Mavic 3 Enterprise (M3E)', app: 'pilot2', imgW: 5280, imgH: 3956, ...fov35(24), shutter: 'mechanical', minInterval: 0.7,
    maxWaypoints: 65535, maxSpeed: 15, battery: 35,
    wpml: { ns: 'http://www.dji.com/wpmz/1.0.2', drone: 77, droneSub: 0, payload: 66, payloadSub: 0, lens: 'wide' },
    note: 'DJI Pilot 2 imports KMZ waypoint routes and KML areas. For straightforward mapping, Pilot 2’s own Mapping route (import the area KML) adds terrain follow and smart oblique.',
  },
  m3t: {
    name: 'DJI Mavic 3 Thermal (wide camera)', app: 'pilot2', imgW: 4000, imgH: 3000, ...fov35(24), shutter: 'rolling', minInterval: 0.7,
    maxWaypoints: 65535, maxSpeed: 15, battery: 35,
    wpml: { ns: 'http://www.dji.com/wpmz/1.0.2', drone: 77, droneSub: 1, payload: 67, payloadSub: 0, lens: 'wide' },
    note: 'DJI Pilot 2 route; photos from the wide camera.',
  },
  custom: {
    name: 'Other (enter camera details)', app: 'fly', imgW: 4000, imgH: 3000, ...fov35(24), shutter: 'rolling', minInterval: 2,
    maxWaypoints: 200, maxSpeed: 10, battery: 20,
    wpml: { ns: 'http://www.uav.com/wpmz/1.0.2', drone: 68, droneSub: 0 },
    note: 'Generic 24 mm-equivalent 12 MP camera. Load a placeholder KMZ from your drone’s app so the model codes match.',
  },
};

/** Ground footprint (m) and GSD (m/px) at height h for a drone profile. */
export function footprintAt(d, h) {
  const across = 2 * h * Math.tan(d.hfov / 2), along = 2 * h * Math.tan(d.vfov / 2);
  return { across, along, gsd: across / d.imgW };
}
export function heightForGsd(d, gsd) { return (gsd * d.imgW) / (2 * Math.tan(d.hfov / 2)); }
