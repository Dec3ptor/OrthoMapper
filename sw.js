// Offline app shell: cache-first for the app's own files; map tiles and everything else go to the network.
const CACHE = 'orthomapper-v111-super';
const SHELL = [
  './', 'index.html', 'viewer.html', 'js/compact.js', 'js/review.js', 'js/pointPreview.js', 'css/app.css', 'css/viewer.css', 'js/splatviewer.js', 'js/splatsources.js', 'js/gallery.js', 'manifest.webmanifest', 'icons/icon.svg', 'icons/icon-192.png',
  'vendor/leaflet/leaflet.js', 'vendor/leaflet/leaflet.css',
  'js/app.js', 'js/scene3d.js', 'js/splatfile.js', 'js/pipeline.js', 'js/worker.js', 'js/trainingPages.js', 'js/pool.js', 'js/tiles.js', 'js/tiff.js', 'js/zip.js', 'js/exports.js', 'js/analysis.js',
  'js/exif.js', 'js/cameras.js', 'js/logs.js', 'js/dataset.js', 'js/geo.js', 'js/linalg.js', 'js/camera.js', 'js/fft.js', 'js/imgproc.js',
  'js/match.js', 'js/tracks.js', 'js/ba.js', 'js/recon.js', 'js/surface.js', 'js/color.js', 'js/render.js', 'js/seams.js', 'js/maxflow.js', 'js/geotiff.js', 'js/proj.js', 'js/gcp.js', 'js/brief.js', 'js/measure.js', 'js/splatMeasure.js', 'js/measurePanel.js', 'js/siteDetect.js', 'js/sitePanel.js', 'js/topImage.js', 'js/aiDetect.js', 'js/aiDetectWorker.js', 'js/objectViews.js', 'js/areas.js', 'js/splatMesh.js', 'js/splatMeshWorker.js', 'js/objects.js', 'js/objectPanel.js', 'js/siteGeometry.js', 'js/regions.js', 'js/regionPanel.js', 'js/liveEnvironment.js', 'js/tools.js',
  'js/sqlite.js', 'js/lidar.js', 'js/lidarfit.js', 'js/gpkg.js', 'js/gridmap.js', 'js/qgis.js', 'js/qgispack.js', 'js/sheet.js', 'js/pdf.js', 'js/plan.js', 'js/plandialog.js', 'js/aoi.js', 'js/areadraw.js', 'js/scratch.js', 'js/finish.js', 'js/gpu.js', 'js/gpurender.js', 'js/gpumatch.js', 'js/dense.js', 'js/gpudense.js', 'js/las.js', 'js/mesh.js', 'js/meshio.js', 'js/model3d.js', 'js/meshdsm.js', 'js/viewer3d.js', 'js/video.js', 'js/mvs.js', 'js/gpumvs.js', 'js/mesh3d.js', 'js/texture3d.js', 'js/splat.js', 'js/splatRecovery.js', 'js/splatsort.js', 'js/gpusplat.js', 'js/splatSurface.js', 'js/projectfile.js', 'js/archiveWriter.js', 'js/recent.js', 'js/scan.js', 'js/scanio.js',
  'js/mission/ui.js', 'js/mission/planner.js', 'js/mission/drones.js', 'js/mission/wpml.js', 'js/mission/terrain.js', 'js/mission/flightsim.js', 'js/mission/sim3d.js', 'js/mission/site.js', 'js/mission/simsplats.js', 'js/mission/replayproject.js', 'js/mission/obstacles.js', 'js/mission/sitemodel.js', 'js/mission/calib.js', 'js/mission/preview.js',
];
self.addEventListener('install', (e) => { e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting())); });
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k.startsWith('orthomapper-') && k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.origin !== location.origin) return;
  // the AI models (tens of MB): the browser and Transformers.js keep those, not a second copy here
  if (url.pathname.includes('/models/')) return;
  // network first so updates arrive, asking the server even when the browser holds a copy (GitHub
  // Pages lets it keep one for 10 minutes); the cache is the fallback for offline use
  const req = e.request.mode === 'navigate' ? new Request(e.request.url, { cache: 'no-cache', credentials: 'same-origin' }) : new Request(e.request, { cache: 'no-cache' });
  e.respondWith(fetch(req).then((r) => {
    if (r.ok) { const copy = r.clone(); caches.open(CACHE).then((c) => c.put(e.request, copy)); }
    return r;
  }).catch(() => caches.open(CACHE).then((c) => c.match(e.request, { ignoreSearch: true }))));
});
