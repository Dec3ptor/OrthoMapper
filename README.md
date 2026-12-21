# OrthoMapper

Turn DJI drone photos into a top-down map (orthomosaic), and plan mapping flights for drones whose
app has no mapping mode, such as the DJI Mini 5 Pro, all in the browser. Photos never leave your
computer: there is no server, and the page works offline once it has loaded.

**Make a map**

1. Pick a folder or files (or drop them on the page). Include flight logs (`.MRK`, CSV exports, `.SRT`, `.GPX`)
   if you have them; they fill in or improve positions. With a big folder the browser reads every file
   before it hands any to the page, which can take a few minutes (longer on a phone, or when the files
   are in cloud storage); the map shows that it is waiting and for how long. If the browser asks to
   "upload" the files, that only lets the page read them: nothing is sent anywhere.
2. *Check photos* reads the metadata and decodes every photo once to measure sharpness, motion blur,
   exposure, flight lines, front/side overlap and how many photos see each spot. It flags problem photos
   (you can switch any photo off) and says what to change next time.
3. Choose a quality and *Build map*. The photos are aligned (feature matching and bundle adjustment
   with GPS and gimbal data as priors), a surface model is built from the tie points (or, optionally,
   a dense surface measured from the photos), brightness is balanced between photos, and the map is
   rendered into tiles you can explore right away.
4. Look at it in 3D (*View in 3D*: the surface, the points, or *Photoreal* Gaussian splats), and
   export: GeoTIFF (tiled, Deflate, with overviews; BigTIFF when large), PNG with world file, KMZ for
   Google Earth, DSM (float32 GeoTIFF, UTM), 3D model (glTF, OBJ, PLY or STL, with the map or the
   photos as its texture), point cloud (LAS, PLY or XYZ, UTM), Gaussian splats (.ply), XYZ tile ZIP,
   camera CSV and an HTML report.
5. Save the project (*Save project*, by the photos, the results or in the 3D view) and open it
   again later with *Open project*: see below.

| Quality  | Map pixel                      | Model             | Seams                          | Tiles       |
|----------|--------------------------------|-------------------|--------------------------------|-------------|
| Draft    | 4× the photo pixel             | best-fit plane    | feathered                      | WebP        |
| Standard | 2× the photo pixel             | smooth terrain    | placed, feathered              | WebP        |
| High     | photo pixel                    | surface (DSM)     | placed, narrow, ghost-free     | WebP 95     |
| Max      | finer than the photo pixel     | surface (DSM)     | placed, multi-band, ghost-free | PNG (lossless) |

**Map only part of the flight.** After loading the photos, *Area to map* in the first card lets you
draw the part you need. Tap its corners on the map, then tap the first corner or *Finish*. To adjust
it, drag a corner, or drag the small dot between two corners to add one. *Load area file* takes a
KML, KMZ or GeoJSON polygon instead; the area KML from the mission planner works, and so does a
DJI mission KMZ. While you draw, the photos the area takes stay bright and the rest fade, with a
count. Only those photos are decoded, matched and aligned. The map, the elevation model, contours
and every export stop at the area's edge. *Map all of it* goes back to the whole flight.

The photos are chosen from where each one points, worked out from its GPS position and gimbal angle
before anything is decoded. Every spot in the area, and a band a tenth of a photo's width around it
(for the error in that estimate), keeps the four photos that see it nearest the middle of their view.
Those are the photos a full build would draw it from, with enough overlap for matching and heights.
Photos that only catch the area at the edge of their view are left out.

On an 87-photo flight over about 12 hectares, an area of about 0.3 ha took 44 of the photos and built in
63 seconds instead of 145; the saving grows with the size of the flight. Nothing is drawn
outside the edge. Without ground control points or RTK, an area built on its own
is placed by fewer GPS positions than the whole flight, so it can sit a metre or a few away from a
full build of the same photos. On a recent drone the two agreed to 0.2 m; on an old one with
GPS-only heights it was about 3.7 m, where two full builds already differ by 1.3 m. Ground control
points or RTK fix that; distances, areas and volumes measured within the map are not affected.

**Watch it work.** A progress box on the map shows the stage, a bar, the count and the time left,
and the map draws what is happening: photos appear at their GPS positions as they are read and light up
as each one is checked; lines join each pair of photos as it is matched; the photos
slide into place while they are aligned and the tie points appear, coloured by height; then each
block of the map is outlined while it is drawn and filled in as it finishes. *Tie points* in the layer
list shows the points again afterwards.

**Seams are placed where the photos agree.** Neighbouring photos never match perfectly: parallax moves
tall things, cars move, and alignment is good to about a pixel. So a seam drawn straight between two
photos shows up wherever it cuts through something. Standard and above split the map into small cells
(about 12 photo pixels) and choose a photo for each cell, keeping each photo near its centre but
putting the borders where neighbouring photos look alike. Seams go around a car or a tree instead of
through it, and run along roads and lawns. The choice is solved by alpha-expansion with minimum cuts
on an 8-connected grid (as in *Interactive Digital Photomontage*, Agarwala et al. 2004), then blended
across the border. *Advanced → Place seams where the photos agree* turns it off.

**Fix a spot by hand.** Some joins cannot be hidden: a pipe or fence that stands off the ground is
seen from two places, so it shifts between neighbouring photos (see *Raised things* below). After a
build, *Choose photo for a spot* lets you tap the problem, see that spot in each photo that covers it,
and pick the one where it looks right. That photo is used inside a circle (3, 8 or 20 m across) and
the join to the photos around it is placed again in a ring outside the circle, again where they agree.
Only the tiles it touches are drawn again (a few seconds), *Undo* puts it back, and the choices are
kept if you build the same map again (for example at another quality).

**Ground control points (GCPs).** If you surveyed targets on the ground, the map can be placed on
them, to centimetres instead of the metres a drone's GPS can be off by.

1. Load the coordinates: *Ground control points → Load GCP file*, or pick the file with the photos
   (a `.csv`, `.tsv` or `.txt` with *gcp* or *control* in its name). Either a table (a name, two
   horizontal coordinates and a height on each line, with or without a header row; comma, semicolon,
   tab or space separated) or an OpenDroneMap / WebODM `gcp_list.txt`, whose marks are read too.
2. The coordinate system comes from the file (the `gcp_list.txt` header, or column names such as
   *lat*, *lon*, *easting*, *northing*); otherwise the app tries latitude/longitude, the photos' UTM
   zone and British National Grid, in either axis order, and uses whichever puts the points among the
   photos. It says what it chose and how far the points are from the photos, and you can choose
   another: WGS 84 latitude/longitude, WGS 84 / ETRS89 / NAD83 / GDA UTM, British National Grid,
   Irish Transverse Mercator, NZTM and SWEREF99 TM.
3. Build a Draft map first (fast), so the app knows where each photo looks.
4. Tap *Mark* next to a point, or its pin on the map. The panel shows each photo that sees the point,
   zoomed in on where it should be; tap the target, then *Next photo*. The first guess comes from the
   survey and the Draft map (often several metres out); after one mark the others are worked out from
   it, and after two they are usually within a few pixels (the dashed circle). Mark each point in at
   least three photos, ideally from different flight lines.
5. Set any point to *Check* to keep it out of the fit and use it only to measure the accuracy, set
   the survey accuracy (1–10 cm), and build again at any quality. A *type* column in the file
   (`control` or `check`) sets this when the file is loaded.

The block of photos is first moved, turned and scaled onto the control points, then adjusted again
with the points held to the survey accuracy, which also corrects the small scale drift that GPS
heights leave in a flight with a vertical camera. With one or two control points only the shift is
fitted. The error at each point (horizontal / vertical) shows in the card, on the pins and in the
report. *Download marks* saves a `gcp_list.txt` (EPSG:4326) for OpenDroneMap or WebODM, and loading
it again restores the marks.

**Do the GCPs agree with the drone?** Before the points move the photos, the app works out where the
photos' own positions (RTK or GPS) put each marked target and compares that with the survey. The card,
the log and the report say what the difference looks like:

- the same shift at every point: the GCPs are probably in a different coordinate system or datum from
  the drone (an approximate conversion, ETRS89 / NAD83 / GDA against WGS 84, or an RTK base set up on
  a wrong position). With RTK the two should agree to a few centimetres; without RTK, metres are normal;
- different shifts at different points: a point marked on the wrong target, or a name or coordinate
  mix-up (the point furthest out is named);
- a scale of a few hundred parts per million: site ("ground") coordinates against grid coordinates;
  a turn: easting and northing swapped or a wrong system;
- a constant height difference: two height systems (above sea level against above the ellipsoid).

Straight-down photos of flat ground can't fix a lens exactly, even with RTK. A lens worked out from the
photos can move their ground by about 1–2% of the flying height (sideways and in height), and a
factory-calibrated lens (DJI *DewarpData*) by a few tenths of a percent in height. A difference smaller
than that is reported as possibly the lens, not as a problem with the coordinates. Whatever the
reading, the map follows the GCPs.

**Ask an AI.** If you are not sure what system the survey is in, or how to convert it,
*Ground control points → Ask an AI…* writes a brief (Markdown; copy it or download it) for a chat
assistant. It holds the site's location and UTM zone, the drone and its RTK status, the GCP file as
loaded and the coordinates the app worked out from it, how well the GCPs agreed with the photos, and
the photo positions. Give it to the assistant with the survey files (the GNSS controller's job or
report, the base station or network details, any site calibration). The brief asks for a
`name,lat,lon,height,type` file in the same frame as the drone's positions, using the official
transformation (OSTN15 for British National Grid, for example). Paste the reply, code block and all,
into the same window and press *Use these points*. The points replace the loaded ones and keep the
marks you made (matched by name); build again and check the agreement. Nothing is sent anywhere by
the app: you choose what to give the assistant.

**Map edges and gaps.** The map is trimmed to the area the tie points cover and the photos see, so
the stretched, doubled edges of the outermost photos are left out (*Map edges* can keep everything
instead), and small detached pieces are dropped. Holes inside the map that no photo covers well can be
left transparent, filled with a colour, or filled smoothly from their surroundings.

Zooming past the finest level does not stretch tiles: the viewer resamples the stored map across
tile edges (bicubic, or nearest-neighbour with *Show pixels when zoomed in*), so there are no tile seams
or blurry borders at any magnification.

**Dense point cloud and true ortho.** By default the map is drawn on a smooth surface from the tie
points (a few thousand), so things that stand up from the ground (walls, kerbs, fences, roof edges,
trees) can lean, double up or break where one photo hands over to the next. *Dense point cloud*
measures a height for every few photo pixels instead, by comparing small patches of the photos that
overlap there at a range of heights (a plane sweep, coarse to fine), and the map is drawn on that:

- **Density**: *Low*, *Medium*, *High* or *Ultra* measure a height every 8, 4, 2 or 1 photo pixels
  (on a typical 2–3 cm flight: about 20, 10, 5 and 2.5 cm). Each step up is about four times the work.
  On a phone, or when the grid would not fit in memory, the app picks a coarser cell and says so.
- **Point filtering**: which heights are kept. *Moderate* keeps those that at least three photos
  agree on clearly; *Mild* also keeps weaker matches and spots only two photos see (on the Brighton
  Beach test set about twice the points: more of trees and grass, with some noise); *Aggressive*
  keeps only the clearest. Heights are never kept where the ground has no texture (water, deep
  shadow, smooth paint) or where several heights fit equally well (a straight edge along the flight
  line). The surface the map is drawn on fills those places in from around them, falls back to the
  tie-point surface where little was measured, and smooths tree crowns more than ground and roofs.
- **Draw the map on**: the dense surface (the default), or still the tie-point surface. The dense
  surface keeps walls, kerbs, fences and roof edges straight across seams. In woodland, where the
  photos can't measure many crowns, the tie-point surface can give a smoother map. Either way, the
  dense heights are used for measuring, the elevation model and the point cloud.
- **True ortho** (on by default when the map is drawn on the dense surface): each spot of the map is taken only from photos
  that see the ground there, not the side of a building or tree standing in front of it. Only
  heights the photos measured reliably (roofs, walls, solid crowns) count as hiding the ground, and
  hidden patches under about 75 cm across are ignored, so noise in the surface doesn't flip photos.

The point cloud is exported as LAS 1.2 (point format 2, with colour; the match score is in the user
data byte) in the map's UTM zone, heights as for the DSM, and the DSM export then uses the dense
heights. With the dense cloud off, the LAS holds the tie points. On the Brighton Beach test set (18
photos) *Medium* takes about a minute on a computer's CPU, on 6.7 cm cells: about 480,000 points
with *Moderate* filtering and 1.2 million with *Mild*. On a phone (emulated), *Low* with *Mild* gave
295,000 points in 45 s. The dense surface is kept between builds while the alignment, density and filtering stay the
same.

**Photo size.** Large photos (a 48 or 50 MP drone camera's are 15 to 50 MB each) are fine to load:
no step works on a photo at its full size unless it needs to. The matching uses copies 1000 to 2400
px across (by the quality), the 3D model's depth maps 640 to 1280 px, the splats 960 to 2800 px;
only the map at *High* and *Max* and the 3D model's texture use the photos whole. *Photo size* (in
the options) caps all of these at 4000, 3000 or 2000 px across, for a quicker build that needs less
memory, with coarser detail: at 2000 px the map's pixel is twice the photos' own on 4000 px photos
(the note under it gives the photos' size and what the cap does to them, and the map's estimate
follows it). Changing it makes the texture and splats again; the map changes at the next build. On
the drone, a 12 MP mode (where the camera has one) gives smaller files with most of the detail a
map or 3D model can use; the full 48 or 50 MP mode adds detail in good light, at four times the
size.

**GPU or CPU.** *Advanced → Processing* chooses where the heavy work runs. *Auto* (the default) uses
the graphics processor through WebGPU when the browser offers one (Chrome and Edge on computers and
Android, Safari 26 on iPhone, iPad and Mac), and the CPU otherwise; *GPU* and *CPU only* force one.
The note under it says which GPU was found. The GPU matches the photos (the patch comparisons behind
the tie points), measures the dense surface, and draws the map (warping each photo onto the surface,
the seams, feathering and multi-band blending): most of a build's time. It gives the same results as
the CPU (the same tie points and heights, and colours within a level or two, from rounding). If the
GPU can't take a piece of work (too many photos reach a block, out of GPU memory, or the GPU stops),
that piece and the rest of that step go on the CPU and the log says so. Auto stays on the CPU in
low-memory mode and when the only "GPU" is a software stand-in, which is slower than the CPU code.

**A computer with two GPUs (built-in graphics and a graphics card).** The app asks the browser for
the high-performance GPU, but Chrome and Edge on Windows ignore that and use the GPU Windows gives
the browser, often the processor's built-in graphics ([Chrome's WebGPU notes](https://developer.chrome.com/docs/web-platform/webgpu/troubleshooting-tips)).
When the GPU found is built-in graphics (Intel UHD, Iris Xe or Core Ultra "Arc Graphics", AMD Radeon
Graphics in a Ryzen), the note under *Processing* and the build log say how to switch: open
`chrome://flags/#force-high-performance-gpu` (Edge: `edge://flags/#force-high-performance-gpu`), set
it to *Enabled* and restart the browser; or in Windows *Settings › System › Display › Graphics* give
the browser the *High performance* GPU and restart it. The note then names the graphics card.

**3D view and 3D models.** After a build, *View in 3D* (under the layers) opens the map as a 3D
surface with the map as its texture, drawn on the graphics processor (WebGPU; the same browsers as
above). Drag with one finger or the left mouse button to turn it, use two fingers or the right
button (or shift-drag) to move, pinch or scroll to zoom, and double-tap a spot to centre on it.
The bar along the bottom chooses *Surface*, *Points* (the dense point cloud, or the tie points,
coloured by height, without one) or *Photoreal*; ⚙ *Options* opens the settings for what is shown
(only those): *Colour* switches between the photo, plain grey and height colours (plain and height
are shaded, to show the shape), *Height* exaggerates the relief up to five times, *Model* and
*Detail* (below), the splats' *Quality* and *Edges*, *View from above* and *Save project*. ⟲ goes back to the
start view, 🎬 makes a video (below), ⬇ downloads what is shown, and the N button turns north back up. On a phone the buttons
show only their icons.

Nothing slow starts by itself. Opening the 3D view shows what has been made already; Gaussian
splats (*Photoreal*) and the full 3D model are made only when you press *Make* in the card that
says what they are and roughly how long they take, and *Cancel* stops them (✕ hides the card and
lets them carry on; the status line keeps the progress). Until the full 3D model is made, the view
shows the quick height-map model; until splats are made, the surface or the points. Choosing
another quality shows the splats you have until the new ones are made.

**Tidy edges.** Splats are trained only where the photos look, so round the edge of the site, and
here and there in the sky, they come out as smears: huge or stretched blobs and a thin haze where
only one or two photos saw anything. *Edges* in ⚙ *Options* (Photoreal) hides them: *Tidy* (the
default) hides splats more than seven times the usual size, needles (much longer than they are wide),
splats far above or below the rest, and the thin spread of splats outside the area most of them
cover; *Tidy more* is stricter on each; *Show all* shows every one. The status line says how many are
hidden. They are only hidden from the view (and its videos): the download and the project keep them.

**Videos.** 🎬 *Video* in the 3D view makes a video of what is shown (the surface, the points or the
splats) to share. Choose a move: *Orbit* (a full turn round), *Arc* (a quarter turn), *Flyby* (a
straight pass, the camera turning to keep the middle in view), *Rise* (from low down, up and back),
*Push in* (closer), *From above* (a slow spin looking down), or *Your moves*: press *Record*, move
round the model as you like (up to two minutes), then *Stop*; the shake of a hand is smoothed out.
The moves start from the view as it is, so set that up first; *Way round* turns them either way and
*Length* sets how long they last. *Preview* plays the move on the screen (a touch stops it). *Shape*
is *Wide 16:9*, *Tall 9:16* (for phone screens and stories), *Square* or *As the screen*; *Size* is
720p or 1080p. *Make video* draws every frame off the screen at a steady 30 a second, however slow
the device, so the video is smooth even where moving the view by hand is not (a phone takes a
while; *Cancel* stops it). The video is an MP4 (H.264), made by the browser's own video encoder
(Chrome, Edge, Safari 16.4 and later); a browser without one records the frames as they are played
instead (WebM in Firefox). When it is done, *Share…* opens the phone's share sheet (on an iPhone,
*Save Video* puts it in Photos), and *Download* saves the file.

**Camera paths (shots made point by point).** For a planned, cinematic shot choose *Your camera path*
as the move (or *✎ Edit as a camera path* to start from any other move, made into points you can
change). A bar replaces the 3D view's buttons and the model shows above it as a viewfinder: the
video's frame is marked on it (the parts outside dimmed, with thirds lines), so what is inside the
frame is exactly what the video shows. Move the view to where the shot starts, pick a *Lens* (the
video's lens, as on a full-frame camera: 14 mm wide to 200 mm zoomed in; a new path starts at about
29 mm) and press *＋ First point*. Move the
view on to where the camera should go next and press *＋ Point here*, and so on. Each point keeps where
the camera is, what it looks at and its lens. The camera glides through the points on a smooth curve,
what it looks at moves just as smoothly, and the lens zooms gradually between them. It starts and
stops gently.

The timeline shows the points as ticks. Drag it to look through the camera at any moment of the
shot. Move the view or the lens there and press *＋ Point here* to add a point at that moment, or
*Update point* when you're on one (at the end of the shot, *＋* carries it on to the new view and
*Update* moves the last point instead); *Delete point* removes the one shown. ▶ plays the shot from where
the timeline is (a touch stops it). *Overview* steps back and draws the path over the model (the camera's
way in white, what it looks at dashed, the points numbered, the camera at the moment shown in
yellow); tap a number to look through the camera there. Under *⋯*: *Frame* is the video's shape,
*Length* stretches or squeezes the whole shot,
*Even pace* spaces the points' times so the camera moves at a steady speed, and *Motion* chooses
between gliding through the points and easing to a stop at each one. *Done* goes back to the video
panel with *Your camera path* chosen. The path is kept with the project. The video shape *Cinema 2.39:1*
gives a widescreen, letterboxed film shape.

The surface is the dense surface when the map has one, else the tie-point surface. It is made into a
mesh of right-angled triangles that are only split where the surface bends, so flat ground takes few
triangles and walls and roof edges many, trimmed to the mapped ground (and the area to map) with no
cracks. *3D model detail* sets how many triangles: *Low* 250,000, *Medium* 1 million, *High* 3
million; the status line says how closely that follows the surface. The same mesh is what *3D model*
downloads, in the format chosen under the exports:

| Format | For | Holds |
|--------|-----|-------|
| glTF (.glb) | Blender, Windows 3D Viewer, web viewers, phones | mesh, map texture (JPEG), unlit material |
| OBJ (.zip) | most 3D, CAD and GIS apps (CloudCompare, MeshLab, QGIS 3D, SketchUp…) | model.obj, model.mtl, model.jpg, offset.xyz, readme.txt |
| PLY | MeshLab, CloudCompare | mesh with colour at each corner |
| STL | 3D printing, CAD | a closed solid: the mesh, walls down from its outline and a flat base (full 3D: its own closed solid, below) |

All of them are in metres in the map's UTM zone, less a whole-metre offset near the middle of the
model (so apps that keep coordinates in single precision still hold millimetres); the offset and
the EPSG code are written in the file (glTF `asset.extras`, OBJ and PLY comments, STL header, and
`offset.xyz` as Pix4D does it) and in the message after the download. OBJ, PLY and STL are Z up;
glTF is Y up as the format requires (x east, y up, z south). Heights are as for the DSM. In Blender,
the .glb opens the right way up; for the OBJ choose Z as the up axis when importing. The texture is
the map itself, up to 8192 px on a computer and 4096 px on a phone (and in the 3D view). On the
Brighton Beach test set (*Medium* dense cloud, 7 cm cells) *Medium* detail gives 1 million
triangles that follow the surface to within 5 mm, and the 3D view opens in about 3 s; the files
are 25 MB (glTF, with a 4572 × 3589 px texture: the map's full detail), 16 MB (OBJ zip), 20 MB (PLY)
and 96 MB (STL, a solid, so twice the triangles plus the walls). The model is kept until the map or the area changes, so the view opens straight
away the next time and downloads in other formats only write the file.

Where the browser has only a software GPU (Chrome with graphics acceleration turned off, for
example), the 3D view still works, drawing off the page and copying each picture in, more slowly.

**Full 3D.** The model above is a height map: one height for each spot on the ground, as seen from
above. That is right for straight-down photos, but walls come out as slopes, and a tree or a car as a
mound, because nothing under an edge was ever seen. *3D model method* (under the exports, and
*Model* in the 3D view) chooses how the model is made:

- *Height map*: as above. Quick, and the best for straight-down mapping flights. Once the project
  has a full 3D model, the height map is made from it instead (the top of the model's surface, cell
  by cell, at its own detail; a lone cell standing over 1 m above all its neighbours is taken as a
  stray bit and lowered). The map's own heights, from far fewer points, can spike where matching
  failed and flatten trees and roofs. Where the model has no surface (its edges, gaps), the map's
  own heights fill in, lifted onto the model's ground nearby so the two meet without a step. This
  height map is also the one used for the DSM download, measuring, the analysis layers, the QGIS
  pack and the simulator. The map image itself is not redrawn on it.
- *Full 3D*: a depth map for every photo (the distance to everything it shows, found by comparing
  small patches with the photos beside it at many distances), the depth maps joined into a 3D point
  cloud where at least two photos agree, a surface fitted to the points (walls, overhangs and the
  sides of things included), gaps bridged (below), simplified to the triangle budget, and textured
  from the photos
  themselves: each triangle takes the photo that sees it best, with neighbouring triangles kept on
  the same photo where it is nearly as good, so the texture has few seams. Slower, and only as good
  as the photos' view of each side.
- *Auto* (the default): full 3D when at least a quarter of the photos are tilted (the gimbal above
  −70°: oblique, orbit or hand-held photos), else the height map.

Full 3D needs photos that see the sides of things: an orbit, the oblique or double-grid patterns of
the planner, or a straight-down flight plus a few angled passes. From straight-down photos alone it
gives much the same as the height map. Depth maps are made from photos at about the detail's size
(*Low* 640 px, *Medium* 960 px, *High* 1280 px, at most 720 px on a phone), the far background of
angled photos (beyond 1.6 times the photo's median distance to its tie points) is left out, and so is everything
outside the area to map. The depth search runs on the GPU when the build does (the same steps as the
CPU code, and the same depths), else in the workers on the CPU. *Points* in the 3D view then shows
the full 3D points, and the point cloud download is those points (the LAS user data is how many
photos agreed on each). The 3D model files are as above, with the photos' texture.

*Gaps.* Where the photos found no points (a plain roof, a dark shadow, glass) the surface would have a
hole. Full 3D first works out roughly, everywhere, what is inside and what is outside (from the
points' facing directions, as Poisson surface reconstruction does, on a coarse grid), then fills each
gap with that rough surface, moved to meet the fitted surface around it, so a gap in a flat roof
closes flat at the roof's height. A bridge is kept only where the points surround the gap: a guess
running off past them (the edge of what the photos saw, a thin patch of stray points) is left out,
so the view and the textured files show only what the photos support. Bridged gaps are textured
from the photos like the rest. Gaps up to about 32 voxels across (8 m at 25 cm voxels) are
bridged; any small hole left after that, up to about 1.5 m across, is closed flat.

*Ground seen at a slant.* A photo that looks across the ground (the far side of an orbit, the
ground beyond a building) gives rows of points that are close together along each row but far
apart from one row to the next. Each point remembers how much ground its pixel covered, the long
way, and where that is more than the mesh's spacing it reaches that much further along the surface
(a flat disc, no thicker than the others), so the rows join into one surface. Before this, each row
could become a thin tube of its own and an orbit's photos a criss-cross lattice of them over the
outer ground. A full 3D model saved in a project before this change is made again from the photos
the next time it is asked for (the photos need adding back).

*STL.* For 3D printing, full 3D's STL is a closed solid of its own, with no holes at all: the same
surface, the rough surface wherever there are no points, and flat sides and a flat base where the
solid meets the edge of its box (its sides cut straight down at the edge of the area the photos
cover, its base a few metres under the lowest ground). It is made at a coarser voxel (at most about
250,000 across the footprint, 120,000 on a phone), so it takes seconds. It is manifold, as a slicer
wants: each edge is shared by exactly two triangles, and where two parts of the solid only touch
along an edge or at a corner (two trees whose crowns meet, say), they are parted by about 3% of a
voxel so that they stay apart once the file is read.

An angled photo sees far past the subject, so full 3D spreads the triangle budget over everything
the photos see well. For more detail on one building or object, draw the area to map around it
before building: only that is made into points and triangles.

The point cloud can also be downloaded as PLY (binary, with colour; for MeshLab, Blender or
CloudCompare) or XYZ text (`x y z r g b`, full UTM coordinates) instead of LAS: *Point cloud format*.

**Photoreal: Gaussian splats.** *Photoreal* in the 3D view shows the scene as Gaussian splats (3D
Gaussian splatting): hundreds of thousands of small, soft, see-through coloured blobs, each with its
own place, size, shape, turn and colour, fitted so that drawn from each photo's position they look
like that photo. Fine, thin, shiny and plain things (leaves, wires, railings, glass, a plain roof)
look as in the photos, where a mesh has holes or lumps. It is for looking, not measuring: a splat is
not a surface, and nothing new is seen (the side no photo saw stays empty or blurred).

- The splats start from the full 3D points (made first if need be: the depth maps), as flat discs
  lying on the surface, coloured as the points. They are then trained on the GPU in a worker, one
  photo at a time: each photo (scaled to *Low* 640, *Medium* 960, *High* 1280 px, undistorted, and
  masked to where the points are, so the sky and the far background are left out) is compared with
  the splats drawn from its camera, and every splat is moved, resized, turned, faded and recoloured
  a little to make the difference smaller. The difference is the original paper's: 0.8 × the mean
  colour difference + 0.2 × D-SSIM (how far the local contrast and structure, in 11 × 11 px
  windows, are from the photo's), so edges and texture count, not only colour. Each photo also
  gets its own exposure (a gain and an offset for each colour, learned with the splats and held
  close to none): a drone's photos are exposed a little differently each, and without it the splats
  would take those differences on as clutter; the splats keep the colours the photos share. Every
  100 steps the splats the photos pull at most are copied (small ones) or split in two (big ones),
  and nearly clear ones go; every 1000 steps all are faded (every 3000 in long runs), so that
  clutter fades away.
- Pruning (*Speedy* only; as Speedy-Splat, Hanson et al., CVPR 2025): at 20, 30 and 40% of the
  steps (while the splats grow) and again at 65, 75 and 85% (after), each splat gets a score from
  every photo (48 at most, spread through them): over the pixels it shows on, how much the picture
  changes with it, (its opacity × the picture's change with its alpha)², summed. The 30% with the
  lowest scores go each time. On a test scene (6 photos, 1,500 steps) Speedy ended with 5 times
  fewer splats than Standard and each step took a quarter less time, but views between the photos
  came out clearly softer (PSNR 27.1 dB against 32.0); gentler versions (the pruned splats grown
  again while growing; a plainer scene) still lost 1 to 3 dB. The paper's own scenes lost far less
  (they grow many more splats than they need); this app grows a fixed share each time, so most of
  its splats count, and pruning them costs detail. Hence Speedy is a choice, not the default. The
  log says how long the scoring took and how many splats were pruned.
- *Fast fine* (after EDGS, Kotovenko et al., and FastGS, Ren et al., 2025): Fine's photo size, with
  three quarters of its splats and 70% of its steps. Two changes make up for the fewer steps. The
  splats start denser: 60% of the most come straight from the points, against a third for the
  others, so most of the scene is in place from the first step and less is left to grow. And the
  splats grown are those where the pictures are most wrong: each step, each splat adds up, over the
  pixels it shows on, its share of the pixel × how far the pixel is from the photo (past a small
  allowance), and those with the most are copied or split, in place of those the photos pull at
  most (no extra pass: it is summed with the gradients). On a test scene (6 photos; a Fine-like run
  of 1,500 steps and 12,000 splats against Fast fine's 1,050 and 9,000) Fast fine came out as sharp
  in views between the photos (PSNR 32.0 dB against 31.9, SSIM 0.948 against 0.947) in 69% of the
  time, with a quarter fewer splats to draw and load. The dense start gives most of that: growing
  where the pictures are wrong helped a little on a scene with one busy patch (+0.1 dB between the
  photos, +0.5 dB in the photos' own views) and made no real difference on an even one. The test ran
  on a software GPU, where the work for each pixel is a large share of a step; on a real GPU the
  splats' share is bigger, so the time saved is likely more.
- *Surface refined* is an experimental preset. Select Photoreal, open the settings,
  choose this quality, close the settings and press Make splats. The source photos
  or scan frames are required. Adaptive and Surface refined are saved separately.
  The new preset fits local planes to the original cloud, checks up to 20 camera
  views and adjusts thickness and position near supported planes twice during growth.
  Each pass can recycle up to 2% of splats when faint points in front of a surface
  conflict with three or more views spanning different directions. A missing or
  occluded view alone never triggers this removal.
  After training, use the View menu to compare Accurate (trained splats),
  Confidence (orange for weak or unknown support, cyan for stronger agreement),
  and Visual completion (small interpolated gaps, when available). Confidence
  estimates agreement with the point cloud, not survey accuracy. The viewer can
  show inferred samples between similar neighbours on a plane, up to 25 cm apart.
  They are stored separately in the project and never used for planning or PLY export.
  Check windows, vegetation and thin objects against the original images.
- *Adaptive* is an optional preset in the 3D view and download options. It keeps the image
  resolution and splat limit of Fast fine, with 4,200 steps on desktop and 3,600 on a phone.
  For thinned point clouds it expands the two surface axes according to the sampling ratio,
  limiting expansion across sharp changes in colour or depth. It gives less weight to errors
  seen only a few times, and adjusts both copies' opacity when cloning a small splat.
  The first 35% of training uses progressively tighter limits on which faint contributions
  can be omitted from the tile lists. The rest uses the full footprint. A strong edge or a
  sparse scan can still need more steps. Compare with Fast fine from a viewpoint between
  the source photos. Each preset is cached separately.
- All presets select the growth cutoff without sorting the whole array. At the splat limit
  the GPU checks for possible deletions before copying the model to the CPU. Unchanged
  passes can stay on the GPU between recovery checkpoints. The processing log counts these
  passes. Large models can still take considerable memory when points grow or are removed.
- Coarse to fine (as DashGaussian): for the first tenth of the steps the photos are used 4 times
  smaller, then twice smaller till 35% of the way, then whole (never under 320 px across; the GPU
  makes the smaller photo). The early steps learn the broad shapes and colours, which need no fine
  detail, at a fraction of the cost.
- No splat sharper than the photos could show it (the 3D filter of Mip-Splatting, Yu et al., CVPR
  2024): each splat keeps the most pixels a metre any photo gave it, and while training its shape is
  blurred by a fifth of such a pixel (its opacity lowered to match), so it cannot shrink into a thin
  needle or a speck that only shows when you look closer than the photos did. When training ends the
  blur is put into its sizes and opacity, so the file holds standard splats. And no splat is more than
  10 times as long as its middle size: long thin needles across the scene are a common fault where few
  photos saw a place. On two test scenes (6 photos, 900 steps, views between the photos scored
  against the truth), the filter changed views from between the photos by under 0.05 dB, made views
  from twice as close 0.1 and 0.3 dB better, views from a much lower angle 0.15 dB better on one and
  0.5 dB worse on the other, and the photos' own views 0.3 to 0.5 dB worse (it keeps the splats from
  copying each photo's every pixel, as meant); the length limit changed nothing there
  (it is for the needles real scenes show). Mip-Splatting's 2D filter was tried in training too: on
  the even scene it made views from twice as far 2.6 dB better, but on the scene with a patch of
  busy, grass-like detail finer than a pixel it made views between the photos 0.5 dB worse, as no
  small splat could be wholly opaque. So training keeps the usual 0.3 px² blur, and the 3D view uses
  the 2D filter only for splats seen from over twice as far as the photos saw them (then the
  opacity is lowered so that many specks finer than a pixel do not add up too bright): views from
  about twice as far gained 0.76 dB on the even scene and 0.16 dB on the busy one, and nearer views
  were unchanged (starting it at the photos' own distance gained more from far off, but cost up to
  0.9 dB in views like the photos'). It needs each splat's sampling, which the app keeps with the
  splats it trains (and in saved projects and scenes) but a `.ply` has no place for: splats opened
  from a `.ply` are drawn as trained.
- Adaptive uses a depth guide only for phone scans with suitable LiDAR points.
  Photo-only projects leave it off. Colour by angle remains off for training.
  The depth guide compares, block by block of each photo, the splats' depth with the surface the
  points show (only where the points are sure of one, and only fading splats, never moving them).
  On the test scenes it changed views between the photos by −0.17 to +0.11 dB, a little better
  where the points lay on plain ground and a little worse where they lay in busy, bumpy detail
  (there the points' mean depth is not what the photos see first), so the guide is limited to phone scans.
  A check that the points lie on a plane (keeping it off grass and hedges) is in but not yet
  measured. Colour by angle (degree-1 spherical harmonics, as the original paper's first band) made
  a scene with shiny surfaces 0.3 dB better between the photos, but a plain scene 0.6 dB worse
  from a much lower angle: a drone's photos all look down at about the same angle, so that part of
  the term learns what the colour already holds and tints views from lower down. Measuring the
  term from each splat's mean direction (as now in the code) should stop that, but is not yet
  measured either. The 3D view and the `.ply` reader do show colour by angle in splat files from
  other tools (their first band).
- *Shorten needles* in the 3D view's options (the same as *Shorten needle-like splats* by
  *Gaussian splats quality* with the downloads; a test, off unless ticked. After the first tick,
  *Make* trains the splats again with needles shortened; both kinds are then kept, as each quality is, and saved
  with the project, so ticking and unticking switches between them at once, and the download is
  the kind shown): a drone's
  photos show each splat's outline across the line they look along, but say much less about its
  length along that line, so training leaves some splats long toward the cameras (needles), which
  look right from where the photos were taken and streak the view from lower down. With it ticked,
  three quarters of the way through training each splat longer along its photos' mean direction
  than it is wide across it is cut down to that width (Σ' = P Σ P, P = I − (1 − k) v vᵀ: from that
  direction its outline is unchanged), and the last quarter fits the splats to the photos again, in
  no extra time. On test scenes flown as a grid straight down from 6 m it changed views from a low
  angle (16°) by +0.14 and +0.37 dB, close up (2× zoom) by +0.02 and +0.19 dB, at 45° by +0.08 and
  −0.17 dB, between the photos by −0.02 and −0.04 dB, and the photos' own views by −0.07 and −0.13
  dB: a little clearer from low and close, a little softer from where the photos were taken, so it
  is not on by default. Measured before settling on that: cutting the splats after training with
  no fitting again made nearly every view worse (by up to 3 dB from low down: their length is not as
  free as it seems, since a grid's outer photos see things up to 30° from straight down); cutting
  a splat to its narrowest width instead of its widest also cut down the upright sheets that make
  the sides of things (45° views 0.8 dB worse). Short trainings have few needles to cut (they
  appear as splats split and grow), so the change shows most on Fast fine, Fine and Finest.
- *Quality* in the 3D view (in the *Make* card and the options; also *Gaussian splats quality* by
  the downloads) sets how sharp they are
  close up: a splat can be no sharper than the photos it learns from, and fine detail needs many
  splats. On a computer *Standard* learns from the photos at 1280 px with 3000 steps and up to
  750,000 splats, *Fast fine* 2000 px, 4900 steps and 1.5 million, *Fine* 2000 px, 7000 steps and 2
  million, *Finest* 2800 px, 12,000 steps and 3.5 million; on a phone 960 px, 3000 and 300,000, 1440
  px, 4200 and 375,000, 1440 px, 6000 and 500,000, and 1800 px, 10,000 and 800,000. Fine takes
  about 5 times as long as Standard, Fast fine about two thirds of Fine's time (above), Finest 10
  to 20 times. For the most detail without the wait, choose Fast fine. *Speedy* is
  Standard with Speedy-Splat's pruning (above): far fewer splats, so quicker to train, to turn in
  the view and to load, and a smaller file, but less fine detail. For the most detail
  in one place, draw the area to map first: the same splats then cover less ground, and each photo
  is cropped to the area (with a margin) before it is scaled to the training size, so the same
  pixels hold more of the photo's own detail: an area a third of a photo across trains at up to
  three times the detail of the whole photo scaled down, in the same time (the log says how much
  more). Zooming in past what the photos show still blurs: the splats can only hold what the
  photos saw, and a person or car that moved between photos comes out as a faint ghost. The photos are
  kept in memory as they are when they fit (160 MB on a phone, 1 GB otherwise); past that, each is
  kept as a JPEG and made whole when its turn comes. Each step the GPU sorts the splats by depth
  (their exact depths), lists each one's 16 px tiles nearest first, and sorts that list by tile
  (radix sorts, 8 bits a pass; the second keeps each tile's splats in depth order). A splat is
  listed only in the tiles its ellipse reaches while it still shows (its opacity counted: a faint
  splat's ellipse is smaller), worked out row of tiles by row, as Speedy-Splat (Hanson et al.,
  2025) does, not in every tile of a square round it: the same picture, from 2 to 3 times fewer
  splat-tile pairs at 1280 to 2800 px, so less to sort and less for each tile to go through. The list's
  room is sized from its length; when the photos first come at a new size (coarse to fine) it now keeps
  three fifths more room, not a third, till the counts show the longest: the photo seen first at a
  size is not always the one that sees the most, and a list past its room leaves its furthest splats
  out of that step (a phone's Fine run logged 24 such steps). The list's
  length stays on the GPU, which sizes its own later work from it, so the page never waits for it:
  each step is sent while the GPU works on the one before. Where the GPU has subgroups (Chrome
  and Edge 134 on), the gradients are summed across each subgroup's pixels (32 on most PC GPUs)
  before they are added up, instead of each pixel adding its own: a tile's pixels add to the same
  splat at the same moment, and such adds wait for each other.
- The log notes where the training's time went: the time a step, how long the photos took to make
  ready and the GPU to set up, each part's share on the GPU (from the GPU's timestamps where it
  offers them, every 20th step), how long the GPU sat idle, the waits for photos, and the work
  every 100 steps (reading the splats back, growing them). Train once on the computer you use and
  the line says what to make faster. On an RTX laptop GPU, *Standard* (750,000 splats, 20 photos)
  took about 100 ms a step, 6 minutes in all, before the subgroup sums.
- It needs WebGPU (Chrome and Edge, Safari 26 on iPhone, iPad and Mac) and a real GPU: it takes a
  few minutes on a computer's GPU, longer on a phone. A software GPU is far too slow (it can be
  tried by setting *Processing* to *GPU*).
- On a phone, keep the screen on and the app in front while it trains: the browser stops a page's
  GPU work when it goes to the background or the phone locks. The app asks the phone to keep the
  screen on while it builds and trains, and keeps a copy of the splats at each growth and otherwise
  every 100 steps once 20 s have passed (a million splats are about 200 MB to read back). If the GPU
  stops anyway it waits, takes the GPU again and carries on from that copy (up to four times in a
  row). Each try's first step waits for each part of the GPU work in turn, to see which part the
  GPU fails on, and checks the GPU's sort on the CPU. When the GPU stopped before the first copy,
  the next try sends each part as a GPU job of its own and goes round the part that failed: the
  gradients the slower way, drawing the simple way (no shared GPU memory), a sort that came out
  wrong one step at a time and then on the CPU. The log says when training went on another way;
  if every try fails, the message lists each (the step, the part, the way) and the sizes.
- The splats are made once and kept (as the model) until the map or the area changes. The 3D view
  sorts them furthest first each time it turns, in a worker of its own: the view goes on turning
  and drawing with the last order while the next is sorted (16 ms for 600,000 splats on a laptop
  CPU, 50 ms for 2 million, which used to hold up every frame of a turn). Each splat is drawn as a
  quad only as big as the part of it that still shows (smaller for faint splats), from 4 corners,
  with one sample a pixel: soft splats gain nothing from the multisampling the surface uses, which
  would blend each of their many layers four times over.
- *Gaussian splats* under the exports downloads them as the standard splat `.ply` (as the original
  paper's code writes it: centre, colour, opacity, sizes and turn; colour by angle too, as `f_rest`,
  when the splats have it), which splat viewers and editors open (SuperSplat, the Polycam and Luma web viewers,
  Blender add-ons, PostShot…). Coordinates as for the 3D model: UTM metres less a whole-metre offset
  (noted in the file's comments), z up, so in a viewer that expects y up turn it upright.

**Phone scans: splats from a LiDAR iPhone or iPad.** Drop (or *Choose folder*) a recording from
the free *Stray Scanner* app, its folder or a zip of it, and the app makes photoreal splats of it
in the 3D view. A browser on an iPhone cannot reach the LiDAR or the phone's own tracking (Safari
on iOS has no WebXR AR or depth), so the recording is made in that app and opened here. It holds
the video (`rgb.mp4`), the camera's position and direction for every frame as the phone tracked
them (`odometry.csv`, ARKit, helped by the LiDAR), the lens (`camera_matrix.csv`) and the LiDAR's
depth maps with their confidence (`depth/`, `confidence/`). So nothing has to be worked out from the
pictures: the hard part of video, where the camera was, comes with the recording, and plain walls
that defeat matching do not matter.
- **Recording.** Walk slowly round the room, or round the thing on a table, two loops at two
  heights, keeping it in view; 30 to 60 s. Copy it off the phone: on a Mac, Finder, the phone,
  *Files*, *Stray Scanner*, drag the folder out (Windows: iTunes); zip it if you like.
- **Frames.** *Frames to use* (80, 150, 250 or 400) are picked spread evenly along the way the
  camera went (how far it moved against the distance to the scene, and how far it turned), the
  steadiest of each stretch (moving and turning least just then, so the least blurred). Each is
  taken out of the video (the browser must play HEVC: Safari, and Chrome or Edge on most
  computers) as a JPEG.
- **Camera axes.** Which way round the poses' camera axes are (ARKit's own, or the app's) is found
  from the depth maps: under the right one, frames a little apart agree on where the walls are.
  The log says how well (*Depth check: … agree on 95% of their LiDAR depths*); low numbers mean the
  phone lost its tracking, and the splats will be blurred.
- **LiDAR points.** The confident depths within 4.5 m, off depth edges (where the sensor smears the
  front onto the back), joined in 1 cm voxels and kept where at least two frames saw them, coloured
  from the frames: the splats start from them, so the room is in place from the first step.
- **The 3D view** opens on the points, from where the phone started; *Make splats* in its card
  trains the splats (choose the quality there, as for photos; nothing starts by itself), and
  *Download splats* then gives the `.ply` (metres, z up,
  from where the recording started). *Copy log* by the processing log copies everything the app
  did, with its version and the browser, to paste into a message.
- **Not yet:** a plain video without the scanner's positions (the app would have to work out the
  camera's path from the pictures), saving a scan in a project file, and the lens's small
  distortion (the scanner's optional `distortion/` tables are not read).

**Open splats or a 3D model saved before.** *Open 3D file* (or drop the file) opens Gaussian splats
or a 3D model (a mesh), from this app or from elsewhere, to view and to plan on:

- **Files read:** glTF binary `.glb` with the Khronos `KHR_gaussian_splatting` extension (the
  ratified layout, and the earlier drafts' `_SCALE` / `_ROTATION` names with log sizes and logit
  opacities; node places and turns applied; degree-1 colour kept), the common 3D Gaussian splatting
  `.ply` (this app's downloads among them) and the compact `.splat`. Not yet: compressed splats
  (`.spz`, or the glTF compression extensions); save those as `.ply` or plain `.glb` first. 3D
  models: a `.glb` of triangles (this app's *3D model* download, its texture kept, or another
  app's) or a `.ply` mesh; not `.obj` yet. *Download 3D model* gives a model, not splats: in
  Photoreal the 3D view's download gives the splats (`.ply`).
- **Placing it.** A file this app saved (its `.ply`, with the UTM notes) opens where it was. Any
  other has no place on the Earth: the card asks you to tap the map where its middle goes (or *My
  location*), and to turn it until it lines up with the satellite picture, which shows the splats
  from above as you go. Up is glTF's up for a `.glb`; for others the axis they spread least along
  (a site is wider than tall), flipped with *Upside down* if that guessed wrong. *Size ×* is for
  splats not in metres (many apps' are not: measure something you know). Its ground (the lower part
  of the lowest splats) is taken as the take-off height, 0 m. The place is remembered for that file;
  *Place again* moves it, and *Download placed .ply* saves it with its place, to open placed anywhere.
- **Using it.** *View in 3D* shows it (splats in Photoreal, or their middles as points; a model
  as it is). *Plan on it* opens the
  planner on the map with its picture from above: *Use this project's site* finds the ground, buildings and
  trees in it for the clearance check, and *Plan in 3D* opens the simulator with the splats as the
  ground, starting from a ring of views around it (there is no photo flight to replay). The
  simulator of a plan uses it as the ground too.

**Save and open projects.** *Save project* puts everything done so far into one file (`.omproj`):
the photo check, the alignment, the surfaces, the map's tiles, the area, the control points and the
seams chosen by hand, the 3D models made (height map or full 3D, with their textures and points),
the Gaussian splats trained (each quality), the settings and the 3D view as it was. *Open project*
(or dropping the file on the page) brings it all back in moments: the map shows at once, and if the
3D view was open when it was saved it opens again where it was, with the splats or the model shown
straight from the file, without making them again. Saving reads the map's tiles once and writes
the file as it goes, so a big project takes seconds, and opening reads only the 3D models and
numbers: the tiles are read from the file as the map shows them. On a computer with Chrome or Edge
it asks where to save, and remembers the project files saved and opened (where they are, not a copy)
under *Recent* by the photo buttons: one click opens one again (the browser may ask to let the page
read it). Elsewhere the file downloads, and *Open project* finds it.
- **The photos are not in the file** (they are big, and on the device already). Measuring, the
  exports from the map and the 3D models and splats already made all work without them. To process
  more (build again, another 3D detail or method, splats of another quality), add the photo folder
  again (*Choose folder*, or drop it on the page): the photos are found by name and size, the results
  stay, and the photo copies the processing needs are made again. Choosing photos for spots needs a
  build after opening (the seams' working data is not kept; the spots already chosen are in the map).
- The file is a zip (stored, zip64 when past 4 GB): `project.json` with the project's data, `bin/`
  with its arrays, `img/` with the textures, `tiles/Z/X/Y.webp` with the map's tiles (the same XYZ
  layout as the tile ZIP).

**Measure and analyse.** After a build, the ruler button at the top left of the map (or *Measure
and analyse* in the side panel) opens the tools. Tap the map to place points; drag a point to move it,
*Undo point* takes the last one off, and *Finish* (or a double-click, or Enter) ends the shape.

- **Point**: position (latitude/longitude and easting/northing) and height.
- **Distance**: length on the map and along the ground, and the height change.
- **Area and volume**: area, perimeter, area along the ground, and the volume above and below a base.
  The base can be a plane through the edge of the shape (for a pile on sloping ground), level at the
  lowest point of the edge (for a pit or a pond), or level at a height you set.
- **Height profile**: a graph of height along a line, with length, climb, descent, the lowest and
  highest points and the steepest stretch. Move along the graph and a marker follows on the map.
  *Cross-sections* adds lines square to the profile at a set spacing and width (like chainages on a
  road or a bank); an area can have *Transects* across it, evenly spaced, in the direction you choose
  or across its long side. Each section has its own graph; step through them with the arrows.

Measures are kept with the map, listed in the side panel, and included in the HTML report (with the
profile graphs). Each can be saved: profiles and sections as CSV (distance, latitude, longitude,
easting, northing, height), and all measures as GeoJSON.

*Colour the map* shades the map by height (with hill shading), by slope, or by plant health
(VARI or GLI, two greenness indices from ordinary colour photos: green leaves score high, bare soil
and paving low; they are not NDVI, which needs a near-infrared camera). Contours can be drawn over
any of them, at a chosen interval or one picked to suit the site, with every fifth line labelled, and
saved as DXF (3D polylines, in the map's UTM zone or the GCPs' projection) or GeoJSON.

Heights are relative to the take-off point, or in the GCPs' height system when the map uses GCPs.
They come from the surface model.

*Check against lidar* compares the map's heights with government airborne lidar of the place,
fetched online where a public service lets a web page read it: Queensland (1 m, 0.5 m in places),
the rest of Australia (Geoscience Australia's 5 m lidar mosaic, where it has some), the USA (USGS
3DEP: 1 m where lidar was flown, 10 m elsewhere), the Netherlands (AHN, 0.5 m) and England
(Environment Agency, 1 m; its server limits how often it is asked). The lidar is bare earth, so the map
is compared on the open ground of each 8 m or so square (trees and roofs only make the map higher),
and a plane is fitted through the differences, robustly: it says how high the take-off point is above
sea level (in the lidar's datum: AHD, NAVD88, NAP or ODN), how much the map leans (the drone's GPS
heights drift in a flight), and how closely the two agree after that. *Show and export heights above
sea level* then adds that plane to the map's heights everywhere they are shown or saved (points,
profiles, contours, the elevation model GeoTIFF, survey plans, QGIS). Without lidar for the place it
says so; with ground control the map already has its heights. Built from the tie points (on the Brighton Beach test set at High,
about 8,600 points on a 3.2 m grid), it shows mounds, banks, buildings and slopes, but not small
things such as kerbs, pipes and posts; with a dense point cloud those show too, down to a few cells
across. Standard smooths the tie-point surface more, and Draft treats the ground as flat, so without a
dense cloud only lengths and areas are offered there.

**Survey plans and QGIS.** *Survey plan* (first in the exports) draws the map as an engineering
sheet. It is in a survey grid, not Web Mercator: the GCPs' projection when the map uses GCPs (British
National Grid, a state plane zone and so on), otherwise the UTM zone. Grid north is up, distances
measure true at the stated scale, and the grid labels are real eastings and northings.

- **Sheet**: A4 to A0, landscape or portrait, at a standard scale (1:200, 1:500, 1:1,000, …) or the
  one that fits the survey.
- **Background**: the photo map, the photo map coloured by height or slope, height or slope colours
  alone, or none for a line drawing.
- **On the map**: contours, labelled every fifth line; measured points, lines and areas;
  sections and transects with codes (A1, A2, … read on the map and on their drawings); GCPs and check
  points; the edge of the survey; and photo positions.
- **Around the map**: a grid of crosses or lines with coordinates, a north arrow with the grid
  convergence (the angle between grid north and true north there), a scale bar and a key.
- **Title block**: title, site, client, drawing number, revision, drawn and checked by, date, scale,
  coordinate system, height datum and notes. The app adds notes on the survey (date, photos, map
  pixel, accuracy of the GCPs, what the heights are above).

The preview redraws as you change things. With *Add sheets*, the PDF goes on to a table of every
measurement (coordinates, lengths, areas, volumes, heights) and the section drawings. Each long or
cross-section is drawn to scale with its chainage, heights, a height scale and any vertical
exaggeration, set out several to a sheet. Choose 150, 200 or 300 dpi for the photo map in the PDF.
Title-block details you type (drawn by, checked by, client) are remembered for next time.

*Download QGIS package* gives a zip to unzip and open in QGIS (tested with 3.34):

- `<name>.gpkg`, a GeoPackage with:
  - the photo map as raster tiles in the survey grid;
  - the measured points, lines, areas and sections, with their figures as attributes;
  - the GCPs, contours (with heights), survey edge and photo positions;
  - a `profile_samples` table of every profile and section, with chainage, coordinates and height.
- `<name>_dsm.tif`, the elevation model as a GeoTIFF in the same grid.
- `<name>.qgs`, a styled project. Its layers are grouped (survey, terrain, site, imagery), labelled,
  and styled to match the PDF. A hillshade and height colours are included, switched off. It has a
  print layout of the same sheet.
- `profiles/`, each profile and section as CSV and as an SVG drawing.
- `README.txt`, explaining what each file is.

Everything is in one coordinate system, so nothing is reprojected, and the paths are relative, so the
folder can be moved. The title block in the layout reads project variables (*Project → Properties →
Variables*): `site`, `client`, `drawing_no`, `revision`, `drawn_by`, `checked_by`, `date`, `heights`,
`notes` and `grid_convergence`, with the title from the project title. To use your own drawing
template, make a layout from your `.qpt` (*Layout Manager → Create from template*) and put
`[% @drawing_no %]`-style expressions in its labels. The same details then fill in your sheet.

**Plan a mission**

Draw an area, pick the drone, and start from a preset (quick or detailed 2D map, trees and crops, 3D
model of buildings, orbit of a structure, hilly site, 3D model / splats of a building or of a wider
area) or set it up yourself:

- **3D model / splats presets** set up several flights at once (they replace the plan's flights), so
  every part of the subject is seen from many heights and angles, each photo sharp and matching:
  - *Of a building* (outline just the building): an orbit at 25 m with the camera at −30°, looking
    across at the walls; an orbit at 45 m, a little wider, at −50°; then an oblique double grid at
    60 m at −60° for the roofs and what is round it. Each orbit takes a photo every 6–8°, and each
    height is no more than twice the one below so the views join up. For a taller building, raise
    the orbits: the low one about level with its top, the next about 1.5–2× its height.
  - *Of a wider area*: an oblique double grid at 60 m with the camera at −45° (each place seen from
    four directions), then a straight-down grid at 80 m.
  - Both stop at each photo with a 1 s pause, at 80–90% front and 70% side overlap. The planner warns
    when orbits are more than twice as high as each other, or take a photo less often than every 10°,
    and gives the camera settings that matter for splats: fixed exposure, white balance and focus,
    even light, and all flights flown in one go.

- **Flights**: a plan is one or more flights over the area, flown one after another in a single
  route, each with its own pattern, height, overlap, camera angle and speed: for example an orbit
  at 30 m, another orbit at 50 m (the camera looking down more steeply), then a grid at 70 m, then
  home. *Add a flight* (+ Orbit, + Grid, + Double grid, + Oblique) copies the one you are editing
  with the new pattern (another orbit goes 20 m higher); tap a flight in the list to change it, and
  move it earlier or later, or remove it, with its arrows and ✕. Between flights at different
  heights the drone climbs before it moves on, or moves before it comes down, so it never cuts
  through what it was flying round; the camera tilts as each flight starts, and no photos are
  taken on those moves. On the map each flight has its own colour and the moves are dashed.
  *At the end* sets what the drone does after the last photo: return home and land (the default),
  land where it finishes, hover there, or fly back to the first waypoint.
- **Pattern** (each flight's): grid; double grid (a second pass at 90°); oblique double grid
  (camera tilted, lines run past the area so its edges are seen from four sides; for 3D models);
  or orbit (a circle around a structure with the camera turned to its centre).
- **Height** (or a target ground resolution), overlap, line direction and speed.
- **Taking photos**: stop at each photo (sharpest, and no rolling-shutter skew), with an optional pause
  before each one so the drone settles; or fly through and shoot every N metres or seconds.
- **Follow the ground**: heights from online lidar where a government publishes it (Queensland,
  Australia, the USA, the Netherlands, England: the same services as *Check against lidar*, about 1 m
  apart, with the elevation tiles for any part they do not cover, lined up with the lidar), online
  elevation (worldwide, bare earth, 3–30 m) or your own GeoTIFF height map. The *Hills* preset uses
  the lidar, and the 3D simulator uses it for its ground when it is chosen. Each waypoint is set to the chosen height above the ground under it, measured from a
  take-off point you place on the map. Flying lines get extra waypoints where the ground bends.

The planner shows lines, photo count, flying time, heights, motion-blur and interval checks, and
splits large areas into several missions by waypoint limit and battery. It then writes a KMZ for the
drone's app. A plan of more than 20 000 photos is not made: the planner says so (with about how many
photos it would take) and notes it in the processing log. Outline a smaller area, or several, fly
higher, or use less overlap.

**Simulate the flight in 3D.** *Simulate the flight in 3D* (under the plan's numbers) flies the
plan before you do: the very KMZ each mission downloads as, so what you watch is what the drone is
given. *Simulate KMZ files* does the same for any DJI waypoint missions (DJI Fly or DJI Pilot 2,
`.kmz`, or its `waylines.wpml` or `template.kml`), made here earlier or elsewhere: one file, or
several at once.

- **Several missions** (a plan split for the battery or the waypoint limit, or several files):
  all of them are in the simulator. *Mission 1 of 3 ▾* at the top lists them, each with its time,
  photos and distance and the total; tap one to show it. They are flown one after another, each
  on a new battery (untick it in the list to stop at the end of each). The other missions' routes
  are drawn faintly. In the planner, ▶ next to a mission opens the simulator at that mission.

- **The ground** is the real ground: heights from the online elevation tiles, with satellite
  pictures, the street map or plain shading on top (*Options*). The route is drawn over it in the
  planner's colours (each run of waypoints at one height and camera angle its own colour; climbs,
  take-off and the way home in grey), with a thin line down from each waypoint to the ground.
- **Your own map as the ground.** Where this project's map covers the flight, the simulator uses
  it (*Options*, *Your map*: *Off*, *Map*, *3D model* or *Splats*): the map's picture on its own
  surface, with the satellite pictures and elevation tiles around it. *3D model* shows the full 3D
  model instead, when one has been made, and *Splats* the Gaussian splats (those last shown in the
  3D view, else the largest made), in the main view and in the drone's camera view. *Open a GeoTIFF…* takes a map from anywhere (an ortho, a DSM or
  DTM, or one of each, in WGS84, Web Mercator or UTM). The map's heights can be in any height
  system: they are lined up with the elevation tiles where both have ground (by the open ground,
  not the trees), and *Notes* says how well they agree. Over your map the height above ground
  counts trees and roofs, when its surface has them (a dense point cloud, or a DSM file); the tie
  points' surface alone is too coarse for that.
- **Replay the flight that took the photos.** *✈ Replay the flight* (under the map's results), or
  *✈ Flight* in the 3D view, opens the simulator on the flight the photos were taken on, over what
  was made from them: the map, the full 3D model, or the splats (from the 3D view, what it was
  showing). Each photo is where the alignment put it (else where its GPS said), the camera turned
  as it was, at the time it was taken; between photos the drone flies straight at the speed that
  takes. Photos more than 3 minutes apart are separate flights (batteries), which the mission list
  plays one after another. The photos' heights are lined up with the map the same way as its 3D
  model, so the camera view looks at the model from where each photo was taken. The take-off, the
  way to the first photo and the way home are guessed (the photos do not show them): the take-off
  is under the first photo, and *Move take-off* puts it where it was. Not for phone scans, which
  have no place on the map.
- **Plan around what stands on a site you have mapped.** In *Plan a mission*, *Site model (3D)*:
  *Use this project's site* reads the open project's full 3D model, else its Gaussian splats —
  never the map's height map, which can be far off (spikes where its matching failed, roofs
  smeared into hills). Points are spread over the model's faces (or taken from the splats' centres,
  the see-through and big soft ones left out); points floating with few others round them (sky,
  reflections, strays) are dropped; in each cell the top is the 90th percentile of the heights there
  and the bottom the 10th, so one stray point makes neither a wall nor a hole. It finds the bare
  ground from those and everything more than 2 m above it, and draws each thing on the map: *probably a tree* (green),
  *probably a building* (orange) or something else (grey), with its height and size. The tree /
  building call is a guess from the colour, how rough the top is and how well it fills a rectangle.
  From then on every route is checked against it: any place the drone would come closer than the
  safety margin (5 m unless set) to the surface — a roof, a crown — or within 2 m of open ground
  (where nothing stands; the margin if that is smaller) is marked red on the map and listed, with how high would be clear. Wires, thin branches and poles are not in it, and
  the map's own accuracy (its GPS, a few metres without ground control) counts too: keep the
  margin and keep watching the drone.
- **Take-off point.** Every waypoint's height is measured from where the drone takes off (DJI's
  missions are *relative to the start point*): take off a metre higher or lower than planned and the
  whole flight is a metre higher or lower; where it stands sideways does not move the waypoints. So
  plans fitted to the ground (*Follow the ground*, the site plans below, the route check) are made
  for one take-off spot, and the plan says which. *Take-off point* keeps a list of spots: *Save where
  I am (GPS)* reads the phone's position for up to 20 seconds (done sooner once it is within 4 m) and
  saves the average of the best readings under a name; *Set on the map* (or dragging the H) sets one
  by hand; *Photo flight start* is where the mapping flight's first photo was taken (its height is
  that flight's take-off height, which the map's heights are measured from). Choose one in the list
  or tap its white H on the map. The phone's GPS height is not used (it is often 10–20 m out): each
  spot's height is the site's 3D model's ground there (else the elevation data), and the list shows
  how much higher or lower the ground is at each spot than at the one chosen — how much the flight
  would move if you took off there instead — and how much the ground varies within the GPS's error
  around the spot chosen.
- **Measure a take-off spot's height with the drone.** The phone cannot measure height well enough
  and a web page cannot read its barometer, but the drone's barometer can: every DJI photo records
  its height above where the drone took off (RelativeAltitude). *Add a calibration flight* (with the
  mapped site's project open) adds a short flight of three photos from the chosen spot over the map
  (straight down from 40 m and 25 m, and from 30 m looking back at the same point). Fly it taking off
  exactly at the spot, then *Load its photos*. For each photo the app draws the map (the ortho on the
  height map) as the camera would have seen it from where the photo's GPS and gimbal angles say it was,
  finds the photo's corners in that drawing, and solves where the camera really was, coarse to fine;
  the spot's height in the map's heights is the camera's height minus its RelativeAltitude. It shows
  each photo's answer and how far apart they are, and how far the map's own photos stray from their
  barometer heights: the measurement is as good as the map's heights (on the 8-photo test map, a photo
  also used for the map gave +0.30 m against the map's own +0.20 m; the map itself strays ±0.8 m).
  Photos from any flight from that spot will do, one is enough. The height is saved with the spot
  and used for its flights (the route check, the 3D site); moving the spot drops it.
- **Plan in 3D** opens the simulator on the site (its splats, else its 3D model or map; its heights
  there the site model's, so what you tap, the rings and *above ground* agree) from the
  take-off point (at first where the photo flight started; *Set take-off point*, or *Move take-off*
  in 3D, to change it). The tops of the things found are ringed. Tap one, then:
  - *Orbit it*: a low orbit looking across at it and one above looking down (and one between when
    the top one is over twice the height of the low one), a photo every 7°, the camera aimed at its
    middle, the low one clear of the ground round it.
  - *Close-up of this wall* (not for trees): rows along the wall tapped, at the distance set, from
    2 m over the ground under the drone to the wall's top, the camera level and facing it. The
    lowest row follows the ground along the wall (on a slope its waypoints step down with it) and
    the rows above spread up to a level top row, so the foot of the wall is in the photos all along.
    Where something on the ground (a bush, a car) keeps the lowest row higher and the level camera
    would miss the foot, one more pass is flown along the lowest row with the camera tilted down to
    the foot there.
  - *Grid over it*: a straight-down grid over its outline, the distance set above its top.
  - *Set up a shot of it* (or *from here*): the main view becomes the drone's camera; drag to turn
    and tilt it, ▲ ▼ ◀ ▶ *Closer* *Further* to move it, with its height, the distance to what it sees
    and its clearance shown, then *Add this shot*. Shots are flown in the order added, the drone
    stopping, turning and tilting for each.
  Each becomes a flight in the planner's list (flown in turn, *Undo* to take the last back), the
  simulator flies the new plan straight away, and the places too close show red there too. Heights
  are above the take-off point; on a slope a thing's foot can be below it, and the planner says when
  waypoints go below the take-off point (some apps refuse that: take off lower down).
- **The flight** is worked out from the mission's own settings: take-off to the safe height, the
  way to the first waypoint, each leg at its waypoint's speed with speeding up and slowing down
  (2 m/s²), stopping at each waypoint or flying through it as its turn mode says, turning in place
  where the heading changes, the actions at each waypoint in order (camera tilt, pause, photo),
  photos every so many metres or seconds where the mission says so, and the end (home at the
  return height and land, land where it finishes, or hover). Speeds, the photo time and the
  battery come from the drone chosen (*Options*, *Drone*); the take-off climb is 4 m/s and the
  descent 3 m/s. Stopping for every photo takes longer than the planner's quick estimate: with
  162 stops, 20 minutes where the plan says 14.
- **Watching it**: ▶ plays it (1× to 50×), the slider goes to any moment, *Follow* keeps the drone
  in the middle, and *Camera* shows what its camera sees (the photo's own 4:3 view at its tilt and
  heading, on the satellite picture) with the overview in the small view, or the other way round.
  The faint blue on the ground is where the photos taken so far land, stronger where they overlap
  (up to six); the white outline is what the camera sees now. The readouts give the height above
  take-off and above the ground under the drone, the speed, the distance from home, the photos
  taken and an estimate of the battery left (of the minutes set).
- **What to check**: *Notes* lists anything to look at: the route going into or near the ground
  (bare-earth heights: trees, poles and buildings are not in them), over 120 m above the ground,
  more than 500 m away, longer than the battery, more waypoints than the drone takes, faster than
  it flies or shoots.
- **Take-off**: heights in a DJI mission are above where you take off, so where you stand matters.
  The planner's take-off point is used when there is one (a KMZ file uses it when it is within
  500 m of the first waypoint); else the take-off is assumed under the first waypoint. *Move
  take-off* (*Options*), then a tap on the ground, puts it where you will stand, and the flight is
  worked out again from there.

It is a model, not DJI's own simulator: wind, the drone's own braking and turning, and DJI Fly's
checks are not in it. Watch the first real flight closely.

## Splat viewer (viewer.html)

A light page that only shows splats and 3D models, at `https://<user>.github.io/<repository>/viewer.html`
(also **Splat viewer** next to *Open 3D file* in the app). It uses the app's own 3D view, so it has
the same splat drawing and sorting, Edges (tidy), Points, video maker and camera paths. A file is
shown upright, as it is (⇅ Flip turns it over, remembered per file); nothing is placed on a map.

It opens splats (.ply, .splat, .glb) from the shared gallery (below), from this device (Open a
file…, or drop one), or from a link to one file (`viewer.html?url=…`). A file opened from the gallery
or a link is kept on the device by itself (Cache Storage) and opens from there next time, without
downloading, offline too; the ones used longest ago go past 30 files or 2 GB (or half the room the
browser gives the page). **🔗 Link** copies a link
that opens the file. **Save compact (.splat)** (in Options) writes a copy at 32 bytes a splat, about
a third of a .ply (the angle-dependent colour is left out). It is written y down, as 3D Gaussian
splatting's own frame, so other splat viewers show it upright, and this one sets it upright again.

## Detect: outlines and labels from splats

**Detect** (bottom bar of the 3D view, splats shown) finds the things in a site seen from above,
outlines them over the model and names them, with their area, size and height. The list can be
filtered by type; tap a thing to pick it out. **GeoJSON** saves the outlines (the model's own
metres) and **Report** a text summary. Two ways, picked at the top of the panel:

**AI: anything** (the default; `js/aiDetect.js`, `js/aiDetectWorker.js`, `js/topImage.js`, `js/objectViews.js`)

- the splats are drawn from straight above as a camera far overhead would see them (each splat's
  footprint blended by opacity, so faint layered splats add up as in the viewer), with the height
  of the surface in each pixel;
- **Segment Anything** (SlimSAM) outlines every distinct thing in that picture, from a grid of
  prompt points as in its "everything" mode; overlapping duplicates are dropped;
- **CLIP** (ViT-B/16) names each outline from about 50 words for what a drone sees around houses,
  streets, farms and parks (roof, tree, lawn, pool, driveway, car, boat, trampoline, solar panels,
  shed, court…) and **your own words** ("Also look for…", comma separated). It names each thing
  **in 3D**: the splats near it are drawn close up from straight above, at the splats' full detail
  (not at the size it has in the picture of the whole site), with everything not part of it faded to
  grey and anything higher than its top cut away (a tree over a car, a taller roof next door). Where
  CLIP is not sure from above (its likeliest word under 60%, or under three times the next), the
  thing is also drawn from three sides at 40° (as a drone passing round it) and the four views'
  answers are averaged, as 3D open-vocabulary methods such as OpenMask3D pool views: from the side a
  car shows windows and wheels, a tree its trunk, a shed its walls;
- the **splats' heights** then check the names: a thing standing 5 m up is not a lawn, a flat
  thing on the ground not a tree or roof; pieces of a lawn, road or roof that touch become one;
- both models are open and run in the browser with Transformers.js (the picture model on the GPU
  where the browser allows, else the CPU). SAM comes with the app (`models/`, 40 MB), CLIP from
  Hugging Face (about 150 MB); both are downloaded once and kept by the browser; the picture of the
  site never leaves the device;
- **memory** (phones get the same result as computers): SAM's attention over the whole picture
  would need two 805 MB tables at once, so the app's copy works through it in 8 slices of rows,
  which gives the same numbers in about a sixth of the memory (`tools/chunk_sam_attention.py`,
  `models/README.md`); outlines are worked out a few points at a time; SAM and CLIP each run in a
  worker of their own that is closed when done (WebAssembly memory is only handed back that way).
  On Safari and every iPhone browser the AI runs on ONNX Runtime's plain build, which avoids a
  WebKit 26 bug where memory keeps growing until iOS closes the page. If a run is ever cut off
  anyway, the next run says so and uses smaller batches (slower, the same result).

**Quick: buildings, trees, pools** (`js/siteDetect.js`; no download, about a second for 750 000 splats)

- a 25 cm grid of the top surface; the ground from the lowest open parts of 12 m blocks (blocks that
  are all roof or canopy take their neighbours' ground); heights are above that ground;
- **edges**: regions grow from cell to cell until a height step (a wall, an eave) or a colour edge;
- **the splats themselves**: hard surfaces are made of flat splats all facing the same way, leaves of
  splats facing every way (measured on a drone splat of houses: roofs agree 0.8–1, leaves 0.6–0.8);
  with the colour (excess green), and how rough the surface is, this gives each region a leafiness;
- raised regions are roofs or trees by their leafiness; low ones lawn, paving or water (blue-cyan and
  flat); dark, flat regions on a roof cut off by colour edges are solar panels;
- roofs are joined across ridges and measured by their outline; canopies are split into crowns, one
  per high point. It also gives roof pitch and which way roof slopes face.

Both are a first look, not a survey: check before relying on them. Sizes assume metres unless the
model is placed on the map or scaled. The AI sees the site at about 1000 pixels across, so on a big
site small things (bins, people) are too small for it.

## Surface training and Save mesh

**Generation: Surface (for meshes)** (3D view: the make card or Options) trains splats that lie flat
on the surfaces, as 2DGS and PGSR do, so they make a clean mesh. It is Adaptive+ with two extra pulls
in the trainer's update step (`js/gpusplat.js`, `SURFACE_TRAINING`):

- **flat**: from 15% of the steps, each splat's thinnest size is pulled down to a twentieth of its
  middle one (a disc), so its facing is the surface's;
- **solid**: after the last opacity reset (from 62%), each splat is pushed to fully solid or clear,
  so the surface is where the splats are, not a haze through it.
- **no 3D anti-aliasing filter** (as 2DGS and PGSR): it thickens every splat and, folded in at the
  end, would leave the discs thicker and faint. On a small test scene this took the share of solid
  splats from almost none to 79%, every one a flat disc, and the photo fit was no worse.

It is as light on memory as Adaptive+ (photos wait in temporary storage, the phone budget is the
same, and **big sites can train in quarters**), at about the same speed.

**Save mesh (.glb)** (Options, splats shown) makes a coloured mesh from any splats (`js/splatMesh.js`,
in a worker). It meshes **what the splats look like**, not the splats one by one (as 2DGS does): the
splats are drawn from nine viewpoints (straight down and eight sides at 45°), and in each picture
every pixel's surface point is where the light through it is half used up (the median depth), on the
disc it falls on, facing the disc's way. Those points, with their colours, go to the app's full-3D
mesher (a signed distance on a voxel grid about one picture pixel across, its zero level cut out,
holes filled, simplified to the triangle budget: 600 000, 300 000 on a phone), and each corner takes
the colour of the points around it.

This matters because real surfaces are made of many see-through splats: on a real Surface run only
about a sixth of the splats end up solid, so a mesher that keeps only solid splats (the first version
of this) gets bits of roof and no ground. Meshing how they look gets the lawns, road, pools and
roofs. About 25 s for a street of 375 000 splats on a laptop (peak about 460 MB), longer on a phone.
The file opens in Blender, game engines and other 3D apps (y up, centred; the offset back to the
model's metres is in the file's extras). Surface splats still give the cleanest mesh; other splats
(or files from other apps) work too, with softer edges.

## Super detail (splats in areas)

**Generation: Super detail (in areas)** (3D view: the make card or Options) trains the site in areas,
one after another, instead of all at once (`js/areas.js`, `js/model3d.js` `trainTiled`):

- **Each area from the photos cropped to it.** Only the photos that see an area well are used, each
  cut down to the area (and a margin round it) before it is scaled to the training size, so an area
  gets up to the photos' own pixels a metre, and its own splat budget. Splitting further than the
  photos' own detail adds nothing, so that is where the planner stops.
- **Sized by the device, not a fixed limit.** How big an area is comes from the detail asked for
  (Options → Super detail: the photos' full detail, 4 times or 2 times one generation) and how many
  splats one training can hold in this device's memory. A phone gets more, smaller areas for the
  same detail rather than less detail (at most 36 areas: past that the detail is lowered).
- **A denser start** on a computer (the high-detail 3D points), so the first splats sit closer to the
  surface.
- **Photo places corrected while training.** The alignment leaves each photo a little off (a pixel
  or so). At this detail that shows as doubled edges, so each area's training also moves each photo
  by a small correction (its centre and turn, by the same gradients that move the splats), from 15%
  to 90% of the steps; the corrections' mean is taken off after each round of the photos, so the
  scene keeps its place on the map. The log gives the corrections (cm and degrees).
- **Kept as it goes.** Each finished area is stored in the browser (Cache Storage), so a run stopped
  part way (the page closed, a crash) carries on from the next area when started again. Only the
  latest run's areas are kept.
- **Shown near the view in full.** When all of it fits what the device can show at once (about 6
  million splats on a computer, 1.5 million on a phone) it is shown whole. Otherwise each area is
  merged for showing (the splats in small cubes merged into one Gaussian each, keeping their spread,
  colour and cover), and the areas nearest the view's centre are swapped in at full detail when the
  view stops moving. **Download splats** writes every splat, area by area from storage, in the same
  map coordinates as any other generation.

The make card says how many areas, how much more detail, and roughly how long (each area takes about
as long as one generation; the estimate learns from the last areas trained on the device). It is
slow by design: for a final, detailed result, not a first look.

## Shared splat gallery

The splat viewer can show a gallery anyone can share splats to (no sign-in) and open from: **⇪ Share
a splat…** in the viewer, **⇪ Share** on a file it shows, or **⇪ Share to gallery** in the app's 3D
view (Options). A shared splat shows at once. **↗** on one opens it in OrthoMapper itself (placed
on the map, for planning and the simulator), and `viewer.html?g=<id>` links straight to it.

The gallery is a grid of cards, each with a picture: the 3D view as the sharer saw it when they
shared it (shown in the share window; turn the view first to change it). The sharer, or you with the
keeper's key, can set a new one from any view with **📷 Picture**; an upload of theirs with no
picture gets one by itself when they open it. Past six uploads a search box shows.

It runs on your own Cloudflare account: a Worker (`cloud/gallery-worker.js`, one file) in front of
an R2 bucket. R2's free allowance is 10 GB stored, with no charge for downloads. The Worker guards
it: files up to 95 MB (`MAX_FILE_MB`), uploads stop at 9.5 GB in all (`MAX_TOTAL_GB`), 10 uploads a
day from one address (`UPLOADS_PER_DAY`), uploads only from your site's pages (`ALLOWED_ORIGINS`),
and a file must really be a .ply, .splat or .glb. Whoever shares a splat can delete it from the
device they shared it from; you can delete any, and set any picture, with the keeper's key
(`ADMIN_KEY`): open `viewer.html?keeper` once on your device and type it (it is kept there; **Turn
off** under the gallery forgets it). Because anyone can upload, check the gallery now and then.

The page has no settings. Another gallery can be tried with `viewer.html?gallery=<its address>`.

Setting it up (the Cloudflare dashboard, a phone's browser will do):

1. Sign up at dash.cloudflare.com (free). Under **R2 Object Storage**, create a bucket named
   `splat-gallery`. (Cloudflare may ask for a payment method to turn R2 on, even within the free
   allowance; the Worker's total limit keeps the gallery inside it.)
2. Under **Workers & Pages**, create a Worker from the "Hello World" start, named `splat-gallery`,
   and deploy it. Then **Edit code**, replace everything with `cloud/gallery-worker.js`, and deploy.
3. In the Worker's **Settings → Bindings**, add an **R2 bucket** binding: name `BUCKET`, bucket
   `splat-gallery`.
4. In **Settings → Variables and secrets**, add `ADMIN_KEY` as a **Secret** (a long random phrase
   only you know), and `ALLOWED_ORIGINS` as text: `https://<user>.github.io`.
5. Copy the Worker's address (`https://splat-gallery.<account>.workers.dev`). Put it in
   `js/gallery.js` (`GALLERY_URL`) so every visitor gets the gallery; until then, open
   `viewer.html?gallery=<the address>` to try it on your own device.

Updating the Worker (for instance to take the cards' pictures): open the Worker, **Edit code**,
replace everything with the new `cloud/gallery-worker.js`, and **Deploy**. Its settings and bucket
stay as they are. Until then the gallery works as before, without pictures.

From a computer instead: `cd cloud && npx wrangler r2 bucket create splat-gallery && npx wrangler
secret put ADMIN_KEY && npx wrangler deploy` (with `cloud/wrangler.toml`).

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
  established (DJI Fly has no import button, and nothing outside DJI's apps can send a mission to the
  controller or drone: their link is closed, and iPhone browsers have no Bluetooth or USB access).
  The planner makes it as short as it can:
  1. **Once:** in DJI Fly, save a few waypoint missions with two or three points anywhere (as many as
     the most missions you fly in one go). DJI Fly names them by date and time; rename them with the
     ✏ in its waypoint list so they are easy to find (e.g. *OM 1*, *OM 2*): DJI Fly keeps the name
     itself, not in the file, so it survives the file being replaced.
     Each mission is a folder named by an ID holding `<ID>.kmz` and `image/ShotSnap.json` (DJI Fly's
     index of waypoint snapshots): on the DJI RC 2 or an Android phone under
     `Android/data/dji.go.v5/files/waypoint/<ID>/`, reached from a computer over USB; on an iPhone
     (RC-N2/RC-N3) in the Files app under *On My iPhone → DJI Fly* (guides give the folder as
     `wayline_mission` or `waypoint`, by DJI Fly version).
  2. **Once:** *Add DJI Fly placeholders* and pick those folders zipped (a zip of the whole `waypoint`
     folder works) or the `.kmz` files inside them, unrenamed, then type each one's DJI Fly name next
     to it. The planner keeps them (with the drone codes DJI Fly wrote) between visits; ✕ forgets one,
     *Forget them* all.
  3. **Each time:** mission 1 goes in place of placeholder 1, mission 2 of placeholder 2, and so on,
     each listed with its placeholder's name. *KMZ* gives the file named `<ID>.kmz`, to copy over the
     original inside its folder. *folder* gives the whole mission folder zipped (`<ID>/<ID>.kmz` and
     `<ID>/image/ShotSnap.json`, the snapshot index empty since the new route has none), named after
     the placeholder: unzip it and copy the folder into `waypoint/`, replacing the old one. On an
     iPhone both open the share sheet (*Save to Files*); elsewhere they download. *Download mission
     KMZ* names every mission with a placeholder the same way.
  4. Copy while DJI Fly is closed or not showing that mission, then restart it (on the RC 2,
     restarting the controller is surest) and open the placeholder mission: it is now yours. Check
     the route and the speed before flying.
  DJI Fly's whole `waypoint` folder, as saved on a DJI RC 2, holds: `<ID>/<ID>.kmz` and
  `<ID>/image/ShotSnap.json` per mission; `map_preview/<ID>/<ID>.jpg`, a 1920×1080 picture of the
  map DJI Fly takes when a mission is saved and shows as the mission's thumbnail in its list; and
  `capability/*.json`, the connected drone's limits (for the Mini 5 Pro: gimbal pitch −90° to 55°,
  speed 0.1–15 m/s, zoom 1–4×, lost-signal actions). The list's name is the save date and time until
  renamed with ✏ in DJI Fly. *folder* adds a list picture of its own: the route in DJI Fly's colours
  with the placeholder's name (or *OM n*) in large letters, so missions are easy to tell apart in the
  list. *DJI Fly: as new missions (test)* writes every mission as a brand-new mission (new IDs) in a
  `waypoint/` folder, to find out whether DJI Fly lists missions copied in that it did not make: if
  it does, no placeholders are needed.
  The files follow DJI Fly's own layout (taken from a mission saved on a DJI RC 2): `template.kml`
  holds only the mission's settings (no waypoints), `waylines.wpml` the waypoints, each action in its
  own group with ids counted through the file, the gimbal pitch in each waypoint's gimbal block, and
  the turn modes DJI Fly writes. When a placeholder is added, its own two documents are kept, and
  each mission is written into them (only the waypoints, distance, time and update time change).
  That DJI Fly's folder shows in the iPhone's Files app is from guides (not checked here on a phone);
  without it, an iPhone needs a Mac or PC (Finder / iTunes file sharing) to reach it.
  With a **DJI RC 2** (DJI Fly runs on the controller), the file has to be copied onto the controller
  over USB (MTP). Besides a computer, an iPhone on iOS 26 can do that itself over a USB-C cable with
  an MTP app from the App Store (*MTP File Transfer*: browsing is free, copying a paid unlock):
  open the RC 2's `Android/data/dji.go.v5/files/waypoint/<ID>/` and copy the sent file over the old
  one. This is from the app's listing and the RC 2's known MTP layout; it has not been tried with an
  RC 2 here. A web page cannot do it (iPhone browsers have no USB access).
- **Limits and caveats**
  - DJI Fly is not a mapping app: missions are capped at around 200 waypoints, so the planner splits
    larger areas.
  - Interval shooting inside DJI Fly missions depends on firmware, so the default is
    **stop-and-shoot**: one waypoint and photo per shot. It is slower but always works, and gives
    the sharpest photos with the Mini's rolling shutter.
  - Heights are relative to the take-off point. With *Follow the ground*, the planner works out each
    waypoint's height above take-off from the height map, so the drone keeps its height above the
    ground. Online elevation is bare earth (no trees or buildings) with about 5–30 m detail, so keep
    a good margin over obstacles. DJI Fly also limits height above take-off (often 120 m), which
    matters when the ground rises a long way from the take-off point.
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

- **Coordinates**: map tiles and the GeoTIFF/PNG use Web Mercator (EPSG:3857). The DSM and the LAS
  point cloud are in UTM (WGS 84, EPSG:326xx/327xx, written into the files) with heights relative to
  the take-off point, or GPS altitude when the photos lack relative altitude. With GCPs, DSM heights are in the GCPs' height system (whatever datum or geoid the survey
  used). The survey plan and the QGIS package are in the GCPs' projection, or UTM without GCPs. The
  photo map is resampled into that grid, and the package's tiles use the map's own pixel size or a
  coarser one, so that very large maps fit in a phone's memory.
- **Accuracy** is that of the drone's GPS: internally consistent to centimetres, but possibly offset
  by 1–3 m overall (more on older drones). RTK photos (M3E with an RTK module; positions from `.MRK`
  files are used when present) or GCPs give centimetre positions. The map is placed only by the
  photos' GPS: on the Brighton Beach test the aligned cameras sit on average 0.2 m from their GPS
  positions, so the app adds no shift of its own.
- **Compared with Google Earth or other background imagery** the map can look shifted by a few
  metres, all in one direction. Most of that is the drone's GPS (above) and the imagery's own error:
  satellite and aerial imagery is often a few metres out, and different dates of it disagree with
  each other. National coordinate systems (ETRS89 in Europe, GDA2020 in Australia, NAD83 in North
  America and others) also drift from the WGS 84 that GPS uses as the continents move, by up to a
  metre or two today, so imagery or survey data tied to one of them can differ by that much. To tell
  which is off, compare the map with two different imagery sources (for example the app's own
  background and Google Earth): if they disagree with each other by a similar amount, it is the
  imagery. For a map that is right in absolute terms, use GCPs or RTK.
- **GCP datums**: GCP coordinates are converted to WGS 84 for the map. British National Grid uses the
  standard seven-parameter conversion, good to a few metres (OSTN15 is not included), and the
  ETRS89 / NAD83 / GDA systems are taken as WGS 84 (they differ by up to about a metre). The map
  still fits the GCPs to centimetres; only its position in the WGS 84 exports carries that difference.
  The GCP card says so when the conversion is approximate. With RTK photos, which are usually in the
  RTK network's own frame (ETRS89 in Great Britain and Europe), the difference also shows as a shift
  against the photos: give the points as latitude/longitude in that frame (*Ask an AI* can help).
- **Headings and heights are checked against the photos.** Some drones record a heading that is
  wrong, by up to 180° on a line flown backwards, or none at all. Each flight line's heading is
  measured from how the picture moves between consecutive photos. Only straight-down photos are
  used for this: in a tilted photo the picture's movement mixes near ground and far horizon, and on
  an orbit the camera turns with the track, so there the gimbal's own heading is trusted. Without
  relative altitude (older firmware), the flying height is measured from the overlap in the same way.
- **Full 3D** is as good as the photos' view of each side: a wall seen by no photo has a hole or a
  guessed surface, and thin things (poles, wires, bare branches) and plain surfaces (white walls,
  still water, glass) leave gaps or noise, as in any photo-based 3D. Gaps the points surround are
  bridged with a smooth guess (a flat roof closes flat; a gap at a corner is rounded); bigger ones and
  those at the edge stay open in the view and the textured files. The STL's closed solid guesses
  everywhere: where no photo saw (behind a building on a one-sided flight) its surface is the rough
  one, and its sides and base are flat cuts. The depth maps take minutes on a CPU (about 4 minutes
  for 31 photos on a 4-core computer at *Medium*); the GPU is much quicker.
- **Gaussian splats** need a real GPU, take minutes to train, and show only what the photos saw: from
  a viewpoint far from every photo they blur and show floating smudges, and with few photos (or
  photos from one side) they look right only from near where the photos were taken.
- **DJI `.txt` flight logs are encrypted**: convert them to CSV first (for example with a log viewer
  that exports CSV) and load the CSV.
- **Tall objects**: the surface model comes from tie points, so very tall trees and building edges
  can show cut lines where two photos see them from different sides. High and Max pick one photo
  there rather than blending two into a ghost.
- **Raised things shift between photos.** Something h metres above the ground moves h × B / H
  between two photos taken B metres apart from H metres up (parallax). Only overlap changes B / H:
  flying higher moves the photos apart by the same proportion. With a Mini 5 Pro at 70% side overlap,
  a pipe 1 m off the ground moves about 43 cm between neighbouring flight lines, so it can look broken
  where a join crosses it; at 80% it is about 29 cm. *Check photos* and the planner say how far it is
  for your flight, and *Choose photo for a spot* fixes the places where it shows.
- **Heights for measuring** come from the tie points, not from matching every pixel, so they are
  spaced a few metres apart (about 2–5 m, depending on the photos and the quality). Volumes of piles,
  banks and pits and the shape of slopes are good; features smaller than about twice the grid spacing
  are smoothed away. Parts of a shape outside the mapped area have guessed heights, and the tools say
  so.
- **Memory**: everything runs in the browser. Hundreds of photos are fine on a desktop with 16 GB;
  for very large jobs, build at Standard first. Phones are much tighter: iPhone Safari allows a tab
  about 1.5–3 GB, workers included, and reloads the page when it takes more. Safari doesn't say how
  much memory the phone has, so the app assumes 2 GB and keeps a build well inside it:
  - Each heavy step (reading a photo, matching a pair, drawing a block of the map) says how much
    memory it needs, and steps run side by side only while they fit within 30% of that on a phone
    (45% on a computer). The alignment runs on its own, with the tie points handed over rather than
    copied, and works on compact arrays.
  - The match-size grey copies of the photos and the finished map tiles are kept in the browser's
    private storage on the device (Origin Private File System) rather than in memory, on a phone
    always and on a computer when there are many. Toledo at Max uses about 660 MB of storage. It is
    cleared when photos are next loaded. Where the storage can't be used (private browsing, a full
    device) they stay in memory.
  - Drawing loads only the photos that reach each block of the map. Multi-band blending (Max) takes
    them one at a time and lets each go once it is added.
  - On a phone, the workers that decode whole photos are replaced every few photos, so the memory
    they used is given back, with a short pause between stages for the browser to take it back.
    The alignment's own worker is ended before the brightness balance and surface model start in a
    fresh one: Safari's JavaScript engine (JavaScriptCore, measured with Bun) holds about twice
    what the alignment uses until it ends, and reuses its working arrays between passes.
  - While the map is drawn, only its three finest zoom levels exist yet (the overviews are made at
    the end). With the map zoomed out to see the whole site, showing them took one tile for every
    few screen pixels: at Max on a phone, 1,750 tiles at zoom 16 for Brighton Beach and several
    thousand for a larger site, each a picture and a layer of its own. That, not the seam step
    that was running at the time, is what made Safari reload the page at Max. Now the live tiles
    show from two zoom levels further out than they are drawn (at most ~100 on a phone screen) and
    only over the photos. Further out, the drawn blocks fill in green on the map instead.
  - If the browser still ends a build, the app notices when the page opens again: the log says
    which stage it stopped in, the app version that ran (each build's log starts with it too) and
    its last steps inside that stage, with sizes, and the next build
    runs in **low-memory mode**. One job runs at a time, workers are replaced after each heavy job,
    there are longer pauses between stages, and the brightness balance runs on the page rather
    than in a worker (the screen waits a moment). It is slower, the map is the same, and the mode
    turns off once a build finishes.

  None of this changes the result. The tests check the leaner code against the earlier versions.
  Brighton Beach at Max gives the same tiles, GeoTIFF and DSM, byte for byte, as before these
  changes, with and without storage. Toledo (87 photos) at Max, measured in Chromium emulating an
  iPhone 13 (the whole tab, workers included):

  | | Before | After |
  |---|---|---|
  | Peak memory | 2.7 GB | 0.82 GB |
  | Photo check | 1.6 GB | 0.6 GB |
  | Alignment | 1.15 GB | 0.68 GB |
  | Build time | 563 s | 446 s |
- **Remaining misalignment**: photos are aligned to about a pixel (the build shows the error). What is
  left shows as a slight double edge only where a seam crosses a sharp line. Shooting on the move
  with a rolling shutter (Mini series) skews each photo slightly, which no alignment can remove.
  Stop-and-shoot missions avoid it.

## Tested with open datasets

| Dataset | Photos | Result |
|---|---|---|
| [Sheffield Park 3](https://github.com/pierotofy/drone_dataset_sheffield_park_3) (Phantom 3 Advanced) | 32 | 32/32 aligned, 1.4 px, 3.3 cm map, about 100 s at High |
| [Brighton Beach](https://github.com/pierotofy/drone_dataset_brighton_beach) (Phantom 3 Advanced) | 18 | 18/18 aligned, 0.6 px, 1.3 cm map, about 60 s at High and 105 s at Max. One line's recorded heading is 178° off; the heading check fixes it. |
| [Toledo](https://github.com/OpenDroneMap/odm_data_toledo) (Phantom 3 Professional) | 87 | No heading or relative altitude in the photos. Both are measured from the photos, and 87/87 align. |
| [Trzycatek](https://github.com/merkato/odm_trzycatek_dataset) (Phantom 3, orbit) | 31 | An orbit of a building, 62 m across at 50 m, the camera tilted 33–39° down. 31/31 aligned, 1.05 px, GPS corrections 2.0 m. *Full 3D* at *Medium*: 31 depth maps and 4.9 million points in about 4 minutes on a 4-core CPU, then 1 million triangles at 22 cm, textured from the photos; the building's walls, a parked car and the trees stand up instead of being mounds. |

None of these come with surveyed GCPs, so ground control was tested on Brighton Beach with five
points made from the photos' own tie points and moved by a known offset (1.7 m, −2.3 m and 31 m up),
written as a UTM table with northing first and no header. The coordinate system and axis order were
found from the photos, the first guess in a photo was 177 px out, 10 px after one mark and under a
pixel after two. After the second build the photos had moved by the offset and the check point was
within 0.6 cm horizontally and 4 cm vertically.

The agreement check and *Ask an AI* were tested the same way with RTK: after a first build the
aligned camera positions were written into the photos as RTK-fixed, and five GCPs were surveyed with
a conversion error (1.2 m east, 0.8 m south, heights 47 m lower) as a latitude/longitude table. The
second build reported a shift the same at every point (to 4 cm) and heights 46.5 m lower, as two
height systems. The rest of the 1.44 m it found, about 0.4 m, was the self-calibrated lens:
between the two builds the focal length moved by 1.6% and the lens centre by 27 px, which moves the
ground by that much at 40 m. The brief, copied and downloaded, held the check, the file and the photo
positions. Pasting the true positions back kept every mark, and after the third build what was left
was reported as within the lens allowance.

Measuring was checked on Brighton Beach at High: a distance and an area measured on the map agreed
with the same points in UTM to 0.04% and 0.07%, and the volume above a level base equalled the area
times the mean height above it.

The survey plan and QGIS package were checked on Brighton Beach at High (UTM 15N), with a distance,
an area, a profile with cross-sections and an area with transects. The PDF passes `qpdf --check` and
came to 3 sheets at 1:500 on A3. The QGIS package opened in QGIS 3.34 from another folder, with every
layer valid, styled, labelled and in EPSG:32615, and its layout exported to PNG and PDF. The photo map
in the GeoPackage was compared with the app's own GeoTIFF by phase correlation: no shift (under
0.1 cm) and a correlation of 0.999. The dialog was also used on an emulated iPhone 13 (Sheffield
Park 3 at Standard, with a check point given in British National Grid). The sheet and package came
out in EPSG:27700, and the package opened in QGIS in that system.

## Development

No build step. Serve the folder with any static server (for example `python3 -m http.server`) and
open `index.html`.

```
npm test                                   # unit tests (node --test)
node tools/e2e.mjs <photo dir> <out dir> [draft|standard|high|max] [--exports|--png]
```

`tools/e2e.mjs` serves the app, loads a photo folder in headless Chromium (Playwright), builds the map,
takes screenshots and saves the exports. Vendored: Leaflet 1.9.4 (BSD-2-Clause).
