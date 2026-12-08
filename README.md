# OrthoMapper

Turn DJI drone photos into a top-down map (orthomosaic), and plan mapping flights for drones whose
app has no mapping mode, such as the DJI Mini 5 Pro, all in the browser. Photos never leave your
computer: there is no server, and the page works offline once it has loaded.

**Make a map**

1. Pick a folder or files (or drop them on the page). Include flight logs (`.MRK`, CSV exports, `.SRT`, `.GPX`)
   if you have them; they fill in or improve positions.
2. *Check photos* reads the metadata and decodes every photo once to measure sharpness, motion blur,
   exposure, flight lines, front/side overlap and how many photos see each spot. It flags problem photos
   (you can switch any photo off) and says what to change next time.
3. Choose a quality and *Build map*. The photos are aligned (feature matching and bundle adjustment
   with GPS and gimbal data as priors), a surface model is built from the tie points, brightness is
   balanced between photos, and the map is rendered into tiles you can explore right away.
4. Export: GeoTIFF (tiled, Deflate, with overviews; BigTIFF when large), PNG with world file, KMZ for
   Google Earth, DSM (float32 GeoTIFF, UTM), XYZ tile ZIP, camera CSV and an HTML report.

| Quality  | Map pixel                      | Model             | Seams                          | Tiles       |
|----------|--------------------------------|-------------------|--------------------------------|-------------|
| Draft    | 4× the photo pixel             | best-fit plane    | feathered                      | WebP        |
| Standard | 2× the photo pixel             | smooth terrain    | feathered, bicubic             | WebP        |
| High     | photo pixel                    | surface (DSM)     | narrow, ghost-free             | WebP 95     |
| Max      | finer than the photo pixel     | surface (DSM)     | multi-band, ghost-free         | PNG (lossless) |

Zooming past the finest level does not stretch tiles: the viewer resamples the stored map across
tile edges (bicubic, or nearest-neighbour with *Show pixels when zoomed in*), so there are no tile seams
or blurry borders at any magnification.

**Plan a mission**

Draw an area, pick the drone, and set the height (or a target ground resolution), overlap, direction,
crosshatch and trigger mode. The planner shows lines, photo count, flying time, motion-blur and
interval checks, and splits large areas into several missions by waypoint limit and battery. It then
writes a KMZ for the drone's app.

## Hosting on GitHub Pages

The app is plain static files (ES modules, no build step), so it can be served from the repository:

1. Push to GitHub.
2. In the repository, go to **Settings → Pages → Build and deployment**, set **Source: Deploy from a
   branch**, then pick the branch and **/ (root)**, and save.
3. The site appears at `https://<user>.github.io/<repository>/` within a minute or two.

It installs as an app (PWA) from the browser menu and then works offline. Desktop Chrome, Edge or
Firefox give the best results: large photo sets need memory, and phones may run out.

## Mission planning for the Mini 5 Pro, Mavic 3 Enterprise and others

### Research summary

- **The Mini 5 Pro has no mapping mode, and third-party apps can't fly it.** DJI hasn't released Mobile
  SDK support for it, so Litchi, Dronelink, Map Pilot and others can't control it. DJI Fly has a
  **Waypoints** feature, and its missions are stored as WPML KMZ files (DJI's waypoint mission format,
  the same family as Pilot 2 and FlightHub 2).
- **Loading a mission into DJI Fly** uses the "placeholder" method that DJI Fly users have
  established:
  1. In DJI Fly, create a waypoint mission with a few points anywhere and save it. This makes a
     mission folder named by a UUID.
  2. Connect the phone or RC to a computer and find
     `Android/data/dji.go.v5/files/waypoint/<UUID>/<UUID>.kmz`.
  3. In OrthoMapper, load that placeholder KMZ (optional but recommended: it copies the drone
     codes and settings DJI Fly wrote). The download is then named `<UUID>.kmz`.
  4. Replace the placeholder file with the downloaded one, keeping the same name, and restart DJI Fly.
     The mission now shows your lines.
- **Limits and caveats**
  - DJI Fly is not a mapping app: missions are capped at around 200 waypoints, so the planner splits
    larger areas.
  - Interval shooting inside DJI Fly missions depends on firmware, so the default is
    **stop-and-shoot**: one waypoint and photo per shot. It is slower but always works, and gives
    the sharpest photos with the Mini's rolling shutter.
  - Heights are relative to the take-off point and don't follow terrain.
  - The file layout and accepted fields can change with DJI Fly updates. Always check the mission in
    DJI Fly's preview, fly a small test area first, and keep visual line of sight and local rules
    (120 m / 400 ft in most places).
  - iOS doesn't expose the DJI Fly folder. Use an Android phone or the DJI RC 2 / RC-N-series
    screen controller connected to a computer.
- **Mavic 3 Enterprise (M3E/M3T)**: DJI Pilot 2 has a mapping mode. You can either:
  - import the area as KML (*Area KML*), and Pilot 2 creates a Mapping route with its own
    settings; or
  - import the KMZ the planner writes (Pilot 2 WPML, distance-triggered photos along each line). It
    shoots on the move, because the M3E has a mechanical shutter.

Drone profiles are in `js/mission/drones.js` (sensor, focal length, shutter type, photo interval,
waypoint limit, battery). The *Custom* profile covers other cameras.

## Notes and limitations

- **Coordinates**: map tiles and the GeoTIFF/PNG use Web Mercator (EPSG:3857). The DSM is a UTM
  GeoTIFF with heights relative to the take-off point, or GPS altitude when the photos lack relative
  altitude.
- **Accuracy** is that of the drone's GPS: internally consistent to centimetres, but possibly offset
  by 1–3 m overall (more on older drones). RTK photos (M3E with an RTK module; positions from `.MRK`
  files are used when present) give centimetre positions.
- **Headings and heights are checked against the photos.** Some drones record a heading that is
  wrong, by up to 180° on a line flown backwards, or none at all. Each flight line's heading is
  measured from how the picture moves between consecutive photos. Without relative altitude (older
  firmware), the flying height is measured from the overlap in the same way.
- **DJI `.txt` flight logs are encrypted**: convert them to CSV first (for example with a log viewer
  that exports CSV) and load the CSV.
- **Tall objects**: the surface model comes from tie points, so very tall trees and building edges
  can show cut lines where two photos see them from different sides. High and Max pick one photo
  there rather than blending two into a ghost.
- **Memory**: everything runs in the browser. Hundreds of photos are fine on a desktop with 16 GB;
  for very large jobs, build at Standard first.

## Tested with open datasets

| Dataset | Photos | Result |
|---|---|---|
| [Sheffield Park 3](https://github.com/pierotofy/drone_dataset_sheffield_park_3) (Phantom 3 Advanced) | 32 | 32/32 aligned, 1.4 px, 3.3 cm map, about 100 s at High |
| [Brighton Beach](https://github.com/pierotofy/drone_dataset_brighton_beach) (Phantom 3 Advanced) | 18 | 18/18 aligned, 0.6 px, 1.3 cm map, about 60 s at High and 105 s at Max. One line's recorded heading is 178° off; the heading check fixes it. |
| [Toledo](https://github.com/OpenDroneMap/odm_data_toledo) (Phantom 3 Professional) | 87 | No heading or relative altitude in the photos. Both are measured from the photos, and 87/87 align. |

## Development

No build step. Serve the folder with any static server (for example `python3 -m http.server`) and
open `index.html`.

```
npm test                                   # unit tests (node --test)
node tools/e2e.mjs <photo dir> <out dir> [draft|standard|high|max] [--exports|--png]
```

`tools/e2e.mjs` serves the app, loads a photo folder in headless Chromium (Playwright), builds the map,
takes screenshots and saves the exports. Vendored: Leaflet 1.9.4 (BSD-2-Clause).
