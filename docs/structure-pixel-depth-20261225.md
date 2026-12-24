# Structure-only pixel depth for the CPU preview — 2026-12-25 JST

Parent `9531b796aac9ea4364c532b31a7cbceb1e393bd1`.
Narrow Python opt-in, no generator/export/CLI/Studio/default geometry
changes. Civilian synthetic skyline scenery, not a surveyed building,
structural engineering design, global physical rendering or artistic
quality pass. No additional dependency, external texture, model,
network resource or charge.

```python
from citymesh import CityParams, generate_city, render_city
city = generate_city(CityParams(preset="tokyo-shinjuku", seed=101, grid_size=2))
render_city(city, width=960, height=600, structure_pixel_depth=True).save("depth.png")
```

## Reproduced root cause and narrow correction

The existing `add_window_bands` places window decals 0.06 m outside
the wall geometry. Nonetheless the old CPU preview sorts **entire**
triangles by mean camera Z (with a -0.16 decal mean-sort bias).
A large wall triangle can be farther at a particular pixel but drawn
later, erasing a triangular part of a nearer window. This is the visible
notch documented in the previous rooftop-support comparison, **not a
missing face in the exported GLB**. The old bias cannot solve arbitrary
pointwise overlapping depth.

The opt-in retains existing geometry, camera, culling, per-triangle
shade/color and decal-biased distance used by the old fog calculation.
It uses only the actual unshifted vertex camera depths for
nearest-structure visibility. At a pixel center, perspective-correct
reciprocal depth is the barycentric sum of the vertex reciprocals.
Constant camera-Z triangles use the direct reciprocal (no false one-ULP
tie); exact computed ties use the original stable mean-depth painter's
later draw order. No new near-depth epsilon masks a nearby surface.
Source projection still rejects a triangle with any vertex Z<=0.5;
full near-plane clipping/antialiasing has not been added.

**The ground deck, shadows and sky remain the original painter**
before the structure layer. Ground does not participate in its depth
buffer. This is not order-independent whole-scene rendering:
terrain/water, ground occlusion and physically cast shadows are
unresolved. The legacy default and explicit false take the old path.

The bounded reciprocal-depth raster is adapted from the same owner's
existing MIT asset
[proofgauge/floramesh `181cdb3ce675c8cc034ad5810ffa49f1147edfcd`,
src/floramesh/raster.py](https://github.com/proofgauge/floramesh/blob/181cdb3ce675c8cc034ad5810ffa49f1147edfcd/src/floramesh/raster.py),
blob `ab16dbecce13501b7b7e36c5828e2bddd8c9d541`.
Both repositories' LICENSE files are the identical 2026 proofgauge
MIT notice; accessed 2026-12-25 JST. The adapted code changes CityMesh
input checks, the existing 0.5 m near rejection and legacy stable sort.
No new third-party code or package.

## Matched actual rendered evidence

![Existing painter, new opt-in, and diagnostic missing-window interior overlay](qa/structure-pixel-depth-20261225.png)

The three rows are:
1. An actual builder-created 10 m box with the original window-band
   function, using a neutral framing ground. The 12 front-visible
   window triangles have no intervening structural object.
2. The first four building spans from an actual Tokyo generator
   district (seed 101, density 1, grid 2, height scale .7), with their
   original vertices/normals/indices and individual existing
   shadow footprints. A neutral rectangular ground was authored only
   to frame this close-up; not claimed as the original roads.
3. That complete, untouched 2x2 generated district with all its real
   roads, ground, sky and shadows.

Each row has identical source, camera and lighting in both render
columns. Columns 1/2 are actual RGB CPU outputs; the red third
column is an explicitly diagnostic overlay on the old frame, not
a texture or new geometry. First two rows are 480x360 SS2
(960x720 raw samples); third is 480x360 SS1.
The comparison PNG SHA-256 is
`538fff03aaa3a71439aaa91fb57d63b4a9ac361eba222659706d9d03cb2417c0`.

The diagnostic verifies the actual projected triangle count and
depths against an independently reconstructed camera
(max float32 camera-Z difference respectively 0, 1.907e-6 and
7.629e-6 m). A material-ID raster made from those same projected
face arrays uses the legacy polygon draw order or the explicit
reciprocal-depth visibility. The isolated box also verifies the
geometric expectation that all front-visible window center samples
are visible in the structure layer (0 blocked by other surfaces).
An independent analytic crossing-depth and constant-depth-tie
test checks the visibility backend. The following material-ID
counts are not counts of physical light sources or final pixel
brightness; raw supersample centers and their eroded core are
compared. The one-pixel erosion excludes edge coverage artifacts.

| Scope | Window center union | New visible centers | Old missed new-visible centers | New interior core | Old missed interior |
|---|---:|---:|---:|---:|---:|
| Isolated box | 16,828 | 16,828 | 3,488 | 15,044 | **2,959** |
| Actual first block | 27,346 | 17,567 | 5,748 | 14,829 | **4,701** |
| Full 2x2 district | 6,897 | 4,067 | 1,520 | 961 | **318** |

Other structure surfaces legitimately occlude 9,779 and 2,830 window
union centers in the last two rows. The new mode does not just paint
every window on top of every building. The old missing triangular
bands are visibly restored while real foreground occlusion remains.
New final RGB differs in 5,798 / 10,912 / 4,632 pixels respectively.
The actual old ground/shadows/sky image passed to the new raster is
byte-identical to rendering only those same existing layers. In the
isolated-box regression the old ordered polygon coordinates and
RGBA face colors match the new candidate inputs byte for byte in
legacy sort order. Every GLB is unchanged before and after rendering.

The five civilian-default checks (Tokyo, Kyoto, Manhattan,
Cyberpunk, European; no other preset separately rendered in this
review) compare the actual exact historical base renderer vs
new default at 240x160 SS1 and SS2: **all ten RGB outputs exact**.
Source generator/exporter/presets/`__init__` untouched.
Existing explicit false and GLB invariance also tested.
The non-opt-in rendering behavior is not deliberately altered.

## Bounded preview and CPU observations

Validate prior to backdrop allocation: bool flag; real finite camera,
ordered bounded geometry and nondegenerate orbit span; integer sides
1..1920, supersample 1 or 2, raw pixels <=3,000,000; actual canonical
float32 positions/unit normals, integer indices, unmasked finite
material RGB and bounded shadow metadata. The limits cover all input
layers: <=120,000 vertices, <=120,000 triangles, <=32 material buckets,
<=512 shadow footprints. Coordinates bounded to +/-1,000,000 m and
projected coordinates <=1e8. Structure raster checks positive finite
depth beyond 0.5, numeric representability, clipped bounding
rectangle work <=30,000,000 samples and bounded consecutive work tiles
<=65,536 samples. Oversized/invalid input fails explicitly, not a
silent fallback. These are per-invocation bounds only, not global
memory, wall time, concurrency or video-throughput guarantees.

Default Tokyo grid5 actual 30,732 vertices, 10,244 input triangles,
5,206 visible structural triangles:
| Preview | Existing painter CPU seconds | Structure depth CPU seconds | Candidate box samples |
|---|---:|---:|---:|
| 480x300 SS1 | .052 / .039 | .101 / .087 | 334,504 |
| 960x600 SS2 | .167 / .195 | 1.558 / 1.520 | 5,351,201 |

Two observed runs in one shared Linux CPU process, not independent RSS
or performance guarantees. The 960 SS2 opt-in is materially slower
(about 8–9x in these samples); this is intended for accurate previews,
not realtime or automatic frame-sequence rendering. The default remains
fast. The raw RGB and one float64 inverse-depth buffer persist for
the structure raster; temporary array/bounding-work limits do not
eliminate other scene allocations.

## Validation and remaining faults

9 scoped cases passed directly from exact new source (projected
perspective oracle, exact constant-depth tie/tile stability, original
near rejection and resource/malformed guards, actual window visibility,
and five civilian default/geometry controls). Invalid mode/camera/
array/shape/budget controls reject with no warning; input guards stop
before sky allocation. Existing historical renderer equivalence was
tested separately, as was GLB byte identity. The standalone comparison
tool reproduces the exact PNG hash, with no external assets:

```sh
PYTHONPATH=src python tools/diagnose_structure_depth.py --output comparison.png
pytest tests/test_structure_pixel_depth.py
```

These checks were executed from exact source loaded into existing
Python/NumPy/Pillow with pytest assertions in memory, not a full
repository pytest/CI run.

Three worst remaining faults:
1. Window bands, buildings and terrain are still deliberately
   stylized; no real skyline/physical material/photorealistic pass.
2. Ground, shadows and sky are still the original painter; no full
   scene depth, near clipping, transparency, reflections or physically
   computed illumination. Alias on very thin structure edges remains.
3. High-resolution accurate CPU preview is significantly slower; no
   realtime/long-form frame throughput or global memory guarantee.
   Explicit Python opt-in only.

Technical visibility correction, **artistic quality HOLD**.
