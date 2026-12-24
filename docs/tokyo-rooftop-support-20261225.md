# Supported decorative rooftop box in the Tokyo preset (2026-12-25 JST)

**Narrow corrective candidate**, based on `4372ee3f2aabdeac9fa1e0897c99b9b7eea62330`.
This is synthetic civilian visual scenery, not a surveyed Tokyo building
or a structural design. No new package, dependency, texture, external
code, network service, or extra cost.

## Reproduced failure

In the original `setback_skyscraper` style, the first body height is
`t1_h = h * uniform(.55, .72)`. The upper tier is created only if
`h - t1_h > 3.0`. Otherwise there is no upper tier, but the rooftop
mechanical box is still placed at `y0 + h`, floating above the actual
first roof at `y0 + t1_h`.

The first affected building in the real Tokyo generator at seed 101,
grid 2, density 1 and height scale 0.35 has center X/Z (-13, -13),
nominal height 5.012866 m and base Y=.3. The **exported float32**
roof is Y=3.843411207 m; the lower penthouse rim is Y=5.312865734 m.
The original gap is 1.469454527 m. Independent inspection of the GLB
POSITION accessor bytes confirms those values; they are not an
inference from a picture.

## Correction

If the small upper tier is omitted, use the full nominal `h` for the
existing, unsplit first wall box and its window bands. Do not add a
second box, change the nominal building height or move the rooftop
box. Keep the same originally drawn `t1_h` for setback decisions and
sign proportions. The actual split case is untouched, and no RNG draw
is added or removed.

The existing decorative penthouse lower rim coincides with the actual
highest roof plane and lies within that roof's rectangular extent.
World X/Z, all nominal heights, building centers, footprints, RNG
states after every building, other scene geometry, and the existing
approximate shadow footprint are preserved. This is visual geometry
support, not material strength or watertight-union proof: the existing
boxes have separate surfaces and omit bottom faces by design.

## Real CPU/GLB comparison

Original and candidate generator blob
`b5e90fc33acc6f826e7dbfc359126f7ad9d12015` /
`605dffee194c624696e16bdbfd15f1cbfe12c9e7`; new test blob
`ac0e98893a307266730e8415d183cc6ba95acd2a`. Exact Python sources
were executed in memory with the existing Python 3.12.16, NumPy and
Pillow; no encoder, disk output or network service. The [glTF 2.0
specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)
(accessed 2026-12-25 JST) defines primitive indexed vertex attributes;
the test reads actual POSITION, NORMAL and index buffers, not the
metadata alone. All material buckets' exported arrays exactly match
their generated source arrays.

| Tokyo seed / scale / grid | Buildings | Floating old → new | Old gap range (m) | GLB bytes old → new |
| --- | ---: | ---: | ---: | ---: |
| 101 / 0.35 / 2 | 16 | 14 → 0 | 1.062–2.728 | 92524 → 99924 |
| 101 / 1 / 2 | 16 | 1 → 0 | 1.919–1.919 | 164852 → 166196 |
| 17 / 0.35 / 2 | 16 | 14 → 0 | 1.181–2.859 | 94040 → 104124 |
| 101 / 0.7 / 3 | 36 | 11 → 0 | 1.522–2.939 | 251580 → 261656 |

All **84 buildings** in these four actual cities were checked:
40 floating decorative boxes before, zero after. Highest roof/rim agree
exactly in the exported float32 world space. All rims fit on their
highest rectangular roof, every tested face has nonzero actual
float32-derived area and its stored normal agrees with the geometric
outward winding. No new duplicate triangles by exact coordinate
comparison (zero before and after in all four cities); no extra box
calls. Only 14, 1, 14 and 11 existing body-box heights change,
respectively. Existing rooftop, signage, traffic/ground, trees and
street lamps are byte-exact; all unaffected buildings are byte-exact.
Building counts, scene bounds, world centers, seed/parameters and
shadow footprints remain identical; all after-building RNG states and
all other box records agree. Window bands remain inside the nominal
wall heights. No claim of global overlap-free solid topology.

Four other civilian styles (Kyoto, Manhattan, Cyberpunk city and
European Oldtown), two seeds each at grid 2, produced eight completely
byte-identical old/new GLBs. The remaining style was not executed in
this focused civilian comparison; its source branch is unmodified.
Tokyo with a real >3 m upper tier is also unchanged.

![Actual exported building subset, before and after](qa/tokyo-rooftop-support-20261225.png)

This comparison decodes the first affected actual generated GLB's
POSITION, NORMAL, indices and materials and renders the isolated
building with the existing CPU preview renderer. It uses identical
shadow metadata and camera settings and a symmetric 3.8 m X/Z camera
framing pad around the isolated bounds so the roof is visible. It
does not alter vertex geometry or substitute a newly drawn building.
The floating box is visibly separated before and touches the highest
roof after. The existing painter-sorted preview still shows irregular
window-band notches and a stylized visual; this is not a Blender
viewport or independent imported-engine judgment. No photorealism
claim.

Seven new scoped regression case bodies passed directly (four real
Tokyo cities with GLB readback and three exact/adjacent floating point
thresholds). The full pytest collection and CI remain independent
verification steps. Actual new source/test case run 0.78 seconds; the
comparison, including generated image, is about two seconds on the
shared CPU (timings not a speed claim). See the
[machine evidence](qa/tokyo-rooftop-support-20261225.json).

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m pytest tests/test_tokyo_rooftop_support.py
```

## Worst remaining faults

1. The stylized city still uses basic walls, roof boxes, window-strip
   decals and an approximate painter-sorted preview. Notches, facade
   material realism and actual engine lighting remain unresolved.
2. Roof contacts are supporting rendered surfaces only; no watertight
   union, building construction, inter-building contact, or measured
   real-world scene is established.
3. The correction adds wall segments or window bands when the body
   extends to nominal height. The above GLBs are modestly larger; the
   triangle-vertex compression opportunity and other scenery defects
   are separate work.

No main merge. No paid resources or external artwork.
