# citymesh

**Commercial-use, MIT-licensed procedural 3D city & district mesh generator** built in pure Python + NumPy.

Generate complete 3D urban blocks — roads, sidewalks, plazas, waterways, multi-story architecture, roofs, glowing windows, streetlamps, trees, and skybridges — from a single deterministic seed, and export directly to **binary glTF 2.0 (`.glb`)** and **Wavefront (`.obj` + `.mtl`)** ready to drag-and-drop into **Blender, Unity, Unreal Engine, Godot, or Three.js**.

![citymesh 3D turntable demo](docs/demo.gif)

---

## Six Architectural District Presets

![citymesh 6-preset proof sheet](docs/proof-sheet.png)

| Preset | Architectural Style | Default Lighting | Highlights |
| --- | --- | --- | --- |
| `tokyo-shinjuku` | Setback skyscrapers | Dusk | Rooftop mechanical penthouses, illuminated window bands, vertical neon signs, arterial avenues |
| `kyoto-machiya` | Traditional wooden townhouses | Golden Hour | Overhanging tiled gable roofs, stone-lined canal with arched bridges, warm paper lanterns, sakura trees |
| `manhattan-midtown` | Art-Deco & steel-glass towers | Day | Stepped limestone/glass skyscrapers with metallic spires surrounding a central green park plaza |
| `cyberpunk-neon` | Brutalist night megablocks | Night | Towering monoliths, cyan/magenta neon crown trims, billboards, rooftop beacons, elevated skybridges |
| `european-oldtown` | Historic pitched-roof blocks | Day | Terracotta hipped & gable roofs, warm plaster facades, cobblestone square with landmark clocktower |
| `desert-oasis` | Terraced sandstone citadel | Golden Hour | Stepped adobe compounds, domed sanctuary landmark, turquoise oasis basin, radiating palm clusters |

---

## Quick Start

```bash
pip install -e .
```

### Export Commercial-Use 3D Meshes (`.glb` & `.obj`)

```bash
# Export binary glTF 2.0 (.glb) with PBR materials & outward normals
citymesh export --preset tokyo-shinjuku --seed 101 --format glb -o shinjuku.glb

# Export both .glb and Wavefront .obj + .mtl
citymesh export --preset kyoto-machiya --seed 202 --grid 6 --format both -o kyoto.glb

# Render a CPU 3D perspective preview PNG
citymesh render --preset cyberpunk-neon --width 1280 --height 720 -o cyberpunk.png

# List all presets
citymesh list
```

### Launch the Local Dark-Mode Web Studio

```bash
citymesh studio --port 8765
```

Open `http://127.0.0.1:8765/` to tweak **Preset**, **Seed**, **Grid Size**, **Building Density**, **Max Height Scale**, **Time of Day**, and **Camera Angle** with live 3D previews and one-click `.glb`, `.obj`, `.mtl`, and `.png` downloads.

### Keep the full district in a still or turntable

The default camera gives a close view that can crop tall towers and the front
edge of the platform. Select **Fit entire district** in Studio or pass `--fit`
to `render`, `sheet` or `demo` for a view of the whole model. To produce a clean
image, clear **Show information bar** or pass `--no-hud` to `render` or `demo`.
These settings affect the rendered images only. Mesh exports keep their
original positions, scale and materials.

For example, try a two-block-wide district with the height multiplier at
2.5. In a new directory, run the following commands.

```sh
citymesh render --preset tokyo-shinjuku --seed 101 --grid 2 --height-scale 2.5 --width 320 --height 180 --supersample 1 -o close.png
citymesh render --preset tokyo-shinjuku --seed 101 --grid 2 --height-scale 2.5 --width 320 --height 180 --supersample 1 --fit -o whole.png
citymesh render --preset tokyo-shinjuku --seed 101 --grid 2 --height-scale 2.5 --width 1080 --height 1920 --supersample 1 --fit --no-hud -o portrait.png
```

In this example the tallest roof in the close view extends above the image.
The fitted view keeps every projected mesh vertex inside the area above
the information bar. For a given district, elevation and output size, it
uses a single camera distance, focal length and vertical centre around
the full 360° orbit. The calculation reserves 4% on each side before
rasterisation. Ground shadows stop at the base in this mode. A tall, narrow
district can leave wide side margins in a landscape image. Small previews
use compact labels, and the bar is omitted below 144 pixels wide or 96 high.

Studio previews and downloads share the selected PNG dimensions. Use
`--supersample 1` to match Studio on the same machine. CLI stills default to
2× supersampling. For local integrations, `/api/render` accepts `w` and `h`
in pixels plus `fit` and `hud` as `0` or `1`. The `height` query parameter
remains the building height multiplier. Studio accepts up to 1920 pixels
on either side and 2,073,600 pixels in total.

To check the camera over a rotation, the labels, saved GIF timing and the
preview/download match, run `python -m pytest -q tests/test_fitted_previews.py`
after installing the development dependencies. The optional Node.js check
simulates a failed preview and retry.

---

## Importing into 3D Engines

All exported meshes use standard **right-handed Y-up coordinates** (1 unit = 1 meter), clean outward-facing CCW triangle winding, unit vertex normals, and PBR `metallicRoughness` + `emissiveFactor` materials:

- **Blender**: `File -> Import -> glTF 2.0 (.glb/.gltf)` (recommended — preserves PBR + emissive materials automatically) or `Wavefront (.obj)`.
- **Unity**: Drag `.glb` (with `glTFast` / `UnityGLTF`) or `.obj` + `.mtl` directly into `Assets/`.
- **Unreal Engine**: Drag `.glb` into the Content Browser (native glTF importer enabled by default in UE5).
- **Godot 4**: Drop `.glb` into `res://` — materials and emissive windows import out of the box.
- **Three.js**: Load directly with `GLTFLoader`:
  ```js
  import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
  new GLTFLoader().load("/shinjuku.glb", (gltf) => scene.add(gltf.scene));
  ```

---

## Python API

```python
from citymesh import CityParams, export_glb, export_obj_mtl, generate_city, render_city

city = generate_city(CityParams(preset="european-oldtown", seed=505, grid_size=5))
export_glb(city, "oldtown.glb")
export_obj_mtl(city, "oldtown.obj")
render_city(city, width=960, height=600).save("oldtown.png")
```

For a short loop without the information bar, keep the same fitted framing
at every angle. At 24 fps, GIF rounding gives the four frames a combined
duration of 170 ms.

```python
from citymesh import render_demo_gif

render_demo_gif("orbit.gif", preset_ids=("kyoto-machiya",), frames_per_preset=4,
                width=240, height=135, fps=24, fit=True, hud=False)
```

The Python functions `render_city`, `render_demo_gif` and `render_proof_sheet`
all accept `fit=True`. They retain the original close camera by default.

The existing CPU preview also has a bounded **structure-only** depth option:
```python
render_city(city, width=960, height=600, structure_pixel_depth=True).save("oldtown-depth.png")
```
This opts into pixel-center perspective depth for buildings and other
3D structure surfaces, eliminating mean-depth painter notches in window
bands. It preserves the old ground/shadow/sky painter, material shades,
geometry, GLB output and default preview. It is a limited, slower Python
preview mode (not global scene depth, production animation or a
photorealism claim). See the
[actual comparisons, resource limits and tests](docs/structure-pixel-depth-20261225.md).

---

## Development & Verification

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## License

MIT License — free for commercial and non-commercial use, modification, and redistribution. See [LICENSE](LICENSE).

## Checking an exported city

`validate_glb(path.read_bytes())` returns the parsed header or raises
`ValueError` for inconsistent Citymesh geometry. It reads the embedded binary
data, including attribute spans, finite positions and normals, position bounds
and triangle indices. This catches a broken index even when the JSON and file
length still look correct. The exporter also checks each nonempty material
mesh before writing the destination. Valid geometry uses little-endian values.

The check covers the dense triangle layout emitted here. External buffers,
sparse accessors, animation tracks and general glTF conformance are outside its
scope. To try the corruption cases locally, run
`python -m pytest -q tests/test_glb_integrity.py`.

### Reproducing an export

Run this in an empty folder. Earlier versions created a GLB when the format
was omitted on a request for `city.obj`. The same request now produces
`city.obj` and `city.mtl` with the correct library reference.

```sh
citymesh export --preset kyoto-machiya --seed 202 --grid 2 -o city.obj
citymesh export --preset kyoto-machiya --seed 202 --grid 2 --format both -o bundle.glb
```

A plain stem defaults to GLB. An explicit single format must match the
extension. The CLI keeps existing destinations unless you pass `--force`.
This also applies to render, sheet and demo. Python export functions retain
replacement by default and accept `overwrite=False`. Use
`export_city(city, "town.glb", fmt="both", overwrite=False)` for a single
checked set. Citymesh stages the set in the destination directory and
rolls back ordinary write failures. Separate files cannot be replaced as
one atomic operation across a system crash. Creating without overwriting
requires a filesystem that supports hard links.

OBJ stores float32 positions and normals with enough significant digits
for exact round trips. Coordinates use meters with Y up. Use a simple
filename without spaces or `#` and keep the MTL beside its OBJ. Studio
also offers a ZIP containing both. The GLB asset extras include preset,
seed, grid size, density, height scale and time of day for replay.

Studio's controls now reproduce the preset values. For example, a previous
step size rounded Kyoto density from 0.92 to 0.90 and camera angles from
44°/32° to 45°/33°. Download URLs now track edits immediately.
Run `python -m pytest -q tests/test_city_exports.py` to check both mesh
formats, rollback, GIF timing and the local Studio downloads.

### Checking Studio menus

To test the native menu colors, form labels and preview at eight window widths,
start Studio on loopback and pass its printed URL to the test. Run this from
the repository root with Node.js, Playwright and its Chromium browser installed
for testing.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `webkit` or `firefox` to use that Playwright browser.
