"""Dark-mode local web studio for interactive 3D city generation and GLB/OBJ export."""

from __future__ import annotations

import io
import json
import math
from contextlib import suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .exporter import build_glb_bytes, build_obj_mtl_strings, build_obj_zip
from .generator import CityParams, generate_city
from .presets import TIME_OF_DAY, list_presets
from .renderer import render_city

STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>citymesh studio — Procedural 3D City Generator</title>
<style>
:root { color-scheme: dark; }
  :root {
    --bg: #0b0f17;
    --panel: #131926;
    --border: #253147;
    --text: #e8eef8;
    --muted: #8ea0bc;
    --accent: #38bdf8;
    --accent2: #22c55e;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); display: grid;
    grid-template-columns: 330px 1fr; min-height: 100vh;
  }
  aside {
    background: var(--panel); border-right: 1px solid var(--border);
    padding: 20px; display: flex; flex-direction: column; gap: 14px; overflow-y: auto;
  }
  h1 { margin: 0; font-size: 20px; letter-spacing: 0.02em; }
  .tag { font-size: 12px; color: var(--muted); margin-top: 2px; }
  label { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  label strong { color: var(--text); font-weight: 600; }
  select, input[type="number"], input[type="range"] { width: 100%; }
  select, input[type="number"] {
    background: #0d1320; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 9px; font-size: 13px;
  }
  .row { display: flex; gap: 8px; }
  .btn {
    background: #1d283d; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 8px 12px; font-size: 13px; font-weight: 600;
    cursor: pointer; text-align: center; text-decoration: none; display: inline-block;
  }
  .btn:hover { border-color: var(--accent); }
  .btn[hidden] { display:none; }
  .btn-primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  .btn-primary:hover { background: #0369a1; }
  .downloads { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 6px; }
  main {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 22px; gap: 14px;
  }
  #preview {
    max-width: 100%; max-height: 76vh; border-radius: 10px;
    border: 1px solid var(--border); box-shadow: 0 18px 48px rgba(0,0,0,0.55);
  }
  .stats {
    display: flex; flex-wrap: wrap; gap: 16px; font-size: 13px; color: var(--muted);
    background: var(--panel); border: 1px solid var(--border);
    padding: 10px 16px; border-radius: 8px;
  }
  .stats span b { color: var(--accent); }
  a.btn:not([href]) {opacity:.5; cursor:default}
  .check {justify-content:flex-start; align-items:center; gap:6px}
  #renderState {font-size:13px; color:var(--muted)}
  #dlPng {grid-column:1 / -1}
  main, aside, .row input {min-width:0}
  @media(max-width:740px) {
    body {display:flex; flex-direction:column}
    main {order:-1; padding:10px}
    aside {padding:14px}
    #preview {max-height:34vh}
    .stats {gap:8px}
  }
</style>
</head>
<body>
<aside>
  <div>
    <h1>citymesh studio</h1>
    <div class="tag">MIT Commercial-Use 3D City Generator</div>
  </div>

  <div>
    <label for="preset"><span>Architectural Preset</span></label>
    <select id="preset"></select>
  </div>

  <div>
    <label for="seed"><span>Seed</span></label>
    <div class="row">
      <input id="seed" type="number" required value="101" min="0" max="999999" />
      <button class="btn" id="randBtn" type="button">Random</button>
    </div>
  </div>

  <div>
    <label for="grid"><span>Grid Size</span><strong id="gridVal">5x5</strong></label>
    <input id="grid" type="range" min="2" max="10" step="1" value="5" />
  </div>

  <div>
    <label for="density"><span>Building Density</span><strong id="densVal">0.90</strong></label>
    <input id="density" type="range" min="0.20" max="1.00" step="0.01" value="0.90" />
  </div>

  <div>
    <label for="height"><span>Max Height Scale</span><strong id="heightVal">1.00x</strong></label>
    <input id="height" type="range" min="0.35" max="2.50" step="0.05" value="1.00" />
  </div>

  <div>
    <label for="tod"><span>Time of Day</span></label>
    <select id="tod">
      <option value="day">Day</option>
      <option value="golden">Golden Hour</option>
      <option value="dusk" selected>Dusk</option>
      <option value="night">Night</option>
    </select>
  </div>

  <div>
    <label for="azimuth"><span>Camera Azimuth</span><strong id="azVal">38°</strong></label>
    <input id="azimuth" type="range" min="0" max="359" step="1" value="38" />
  </div>

  <div>
    <label for="elevation"><span>Camera Elevation</span><strong id="elVal">31°</strong></label>
    <input id="elevation" type="range" min="15" max="65" step="1" value="31" />
  </div>

  <div>
    <label for="size">PNG preview and download</label>
    <select id="size">
      <option value="960x600">960 × 600</option>
      <option value="320x180">320 × 180</option>
      <option value="1280x720">1280 × 720</option>
      <option value="1920x1080">1920 × 1080</option>
      <option value="1080x1080">1080 × 1080</option>
      <option value="1080x1920">1080 × 1920</option>
    </select>
    <label class="check"><input type="checkbox" id="fit"> Fit entire district</label>
    <label class="check"><input type="checkbox" id="hud" checked> Show information bar</label>
  </div>

  <div class="downloads">
    <a class="btn btn-primary" id="dlGlb">Download .GLB</a>
    <a class="btn btn-primary" id="dlPair">OBJ + MTL (.zip)</a>
    <a class="btn" id="dlObj">Download .OBJ</a>
    <a class="btn" id="dlMtl">Download .MTL</a>
    <a class="btn" id="dlPng">Download .PNG</a>
  </div>
</aside>

<main>
  <img id="preview" alt="3D City Preview" />
  <div id="renderState" role="status"></div>
  <button class="btn" id="retry" type="button" hidden>Retry preview</button>
  <div class="stats" id="stats" role="status">Loading city mesh…</div>
</main>

<script>
let presets = [];
const el = id => document.getElementById(id);

function queryStr() {
  const p = new URLSearchParams({
    preset: el("preset").value,
    seed: el("seed").valueAsNumber,
    grid: el("grid").value,
    density: el("density").value,
    height: el("height").value,
    tod: el("tod").value,
    azimuth: el("azimuth").value,
    elevation: el("elevation").value,
  });
  return p.toString();
}

let timer = null;
let statsKey = "";
let revision = 0;
const downloads = {dlGlb:"export.glb", dlPair:"export.zip", dlObj:"export.obj", dlMtl:"export.mtl", dlPng:"render"};
function previewQuery() {
  const [w, h] = el("size").value.split("x");
  const view = new URLSearchParams({w, h, fit: +el("fit").checked, hud: +el("hud").checked});
  return queryStr() + "&" + view;
}
function scheduleRefresh() {
  const request = ++revision;
  el("gridVal").textContent = el("grid").value + "x" + el("grid").value;
  el("densVal").textContent = Number(el("density").value).toFixed(2);
  el("heightVal").textContent = Number(el("height").value).toFixed(2) + "x";
  el("azVal").textContent = el("azimuth").value + "°";
  el("elVal").textContent = el("elevation").value + "°";
  clearTimeout(timer);
  el("retry").hidden = true;
  // Update all destinations immediately, before the preview debounce.
  const valid = el("seed").validity.valid;
  for (const [id, route] of Object.entries(downloads)) {
    if (!valid) el(id).removeAttribute("href");
    else el(id).href = "/api/" + route + "?" + (id === "dlPng" ? previewQuery() + "&download=1" : queryStr());
  }
  if (!valid) {
    statsKey = "";
    el("stats").textContent = "Enter an integer seed from 0 to 999999.";
    el("renderState").textContent = "";
    el("preview").removeAttribute("src");
    return;
  }
  el("renderState").textContent = "Updating preview…";
  const params = new URLSearchParams(queryStr());
  params.delete("azimuth");
  params.delete("elevation");
  const key = params.toString();
  if (key !== statsKey) {
    statsKey = "";
    el("stats").textContent = "Updating city…";
  }
  timer = setTimeout(() => {
    refreshPreview(request);
    if (key !== statsKey) refreshStats(key);
  }, 140);
}

async function refreshPreview(request) {
  const image = el("preview");
  image.src = "/api/render?" + previewQuery();
  try {
    await image.decode();
    if (request !== revision) return;
    el("renderState").textContent = image.naturalWidth + " × " + image.naturalHeight + " PNG";
  } catch {
    if (request !== revision) return;
    image.removeAttribute("src");
    el("renderState").textContent = "Could not load the PNG preview.";
    el("retry").hidden = false;
  }
}

async function refreshStats(key) {
  statsKey = key;
  el("stats").textContent = "Updating city…";
  let st;
  try {
    const res = await fetch("/api/stats?" + key);
    st = await res.json();
    if (!res.ok) throw new Error(st.error);
    if (key !== statsKey) return;
  } catch (error) {
    if (key === statsKey) {
      el("stats").textContent = "Could not load city. " + error.message;
      el("retry").hidden = false;
      statsKey = "";
    }
    return;
  }
  el("stats").innerHTML =
    "<span>Vertices <b>" + st.vertex_count.toLocaleString() + "</b></span>" +
    "<span>Triangles <b>" + st.triangle_count.toLocaleString() + "</b></span>" +
    "<span>Buildings <b>" + st.building_count + "</b></span>" +
    "<span>Trees <b>" + st.tree_count + "</b></span>" +
    "<span>Lamps <b>" + st.lamp_count + "</b></span>";
}

async function init() {
  const res = await fetch("/api/presets");
  presets = await res.json();
  const sel = el("preset");
  for (const p of presets) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = p.title;
    sel.appendChild(opt);
  }
  sel.addEventListener("change", () => {
    const p = presets.find(x => x.id === sel.value);
    if (p) {
      el("height").value = "1";
      el("seed").value = p.default_seed;
      el("grid").value = p.default_grid;
      el("density").value = p.density;
      el("tod").value = p.default_time;
      el("azimuth").value = Math.round(p.camera_azimuth);
      el("elevation").value = Math.round(p.camera_elevation);
    }
    scheduleRefresh();
  });
  el("randBtn").addEventListener("click", () => {
    el("seed").value = Math.floor(Math.random() * 99999);
    scheduleRefresh();
  });
  el("retry").addEventListener("click", scheduleRefresh);
  for (const id of ["seed", "grid", "density", "height", "tod", "azimuth", "elevation", "size", "fit", "hud"]) {
    el(id).addEventListener("input", scheduleRefresh);
  }
  sel.dispatchEvent(new Event("change"));
}
init().catch(() => { el("stats").textContent = "Could not load city presets."; });
</script>
</body>
</html>
"""


def _parse_params(qs: dict[str, list[str]]) -> tuple[CityParams, float | None, float | None]:
    def first(key: str, default: str | None = None) -> str | None:
        vals = qs.get(key)
        return vals[0] if vals else default

    preset = first("preset", "tokyo-shinjuku") or "tokyo-shinjuku"
    seed = int(first("seed")) if first("seed") is not None else None
    grid = int(first("grid")) if first("grid") is not None else None
    density = float(first("density")) if first("density") is not None else None
    height = float(first("height", "1.0") or "1.0")
    tod = first("tod")
    if tod is not None and tod not in TIME_OF_DAY:
        raise ValueError("Unknown time of day")
    az = float(first("azimuth")) if first("azimuth") is not None else None
    el = float(first("elevation")) if first("elevation") is not None else None

    if any(x is not None and not math.isfinite(x) for x in (az, el)):
        raise ValueError("Camera angles must be finite")
    return (
        CityParams(
            preset=preset,
            seed=seed,
            grid_size=grid,
            density=density,
            height_scale=height,
            time_of_day=tod,
        ),
        az,
        el,
    )


def _preview_options(qs: dict[str, list[str]]) -> tuple[int, int, bool, bool]:
    width = int(qs.get("w", ["960"])[0])
    height = int(qs.get("h", ["600"])[0])
    if not (1 <= width <= 1920 and 1 <= height <= 1920 and width * height <= 1920 * 1080):
        raise ValueError("Studio PNGs support up to 1920 pixels per side and 1920 × 1080 pixels total")
    hud = qs.get("hud", ["1"])[0]
    fit = qs.get("fit", ["0"])[0]
    if hud not in ("0", "1") or fit not in ("0", "1"):
        raise ValueError("hud and fit must be 0 or 1")
    return width, height, hud == "1", fit == "1"


class _StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send(
        self,
        body: bytes,
        content_type: str,
        *,
        status: int = HTTPStatus.OK,
        filename: str | None = None,
    ) -> None:
        with suppress(BrokenPipeError, ConnectionResetError):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)

        if parsed.path in ("/", "/index.html"):
            self._send(STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if parsed.path == "/api/presets":
            payload = [
                {
                    "id": p.id,
                    "title": p.title,
                    "subtitle": p.subtitle,
                    "default_seed": p.default_seed,
                    "default_grid": p.default_grid,
                    "density": p.density,
                    "default_time": p.default_time,
                    "camera_azimuth": p.camera_azimuth,
                    "camera_elevation": p.camera_elevation,
                }
                for p in list_presets()
            ]
            self._send(json.dumps(payload).encode("utf-8"), "application/json")
            return

        if parsed.path not in ("/api/stats", "/api/render", "/api/export.glb", "/api/export.obj",
                               "/api/export.mtl", "/api/export.zip"):
            self._send(b"Not Found", "text/plain; charset=utf-8", status=HTTPStatus.NOT_FOUND)
            return
        try:
            params, az, el = _parse_params(qs)
            if parsed.path == "/api/render":
                width, height, hud, fit = _preview_options(qs)
            city = generate_city(params)
        except Exception as exc:
            self._send(json.dumps({"error": str(exc)}).encode("utf-8"), "application/json", status=400)
            return

        if parsed.path == "/api/stats":
            s = city.stats
            payload = {
                "preset": s.preset,
                "seed": s.seed,
                "grid_size": s.grid_size,
                "vertex_count": s.vertex_count,
                "triangle_count": s.triangle_count,
                "building_count": s.building_count,
                "tree_count": s.tree_count,
                "lamp_count": s.lamp_count,
                "block_count": s.block_count,
            }
            self._send(json.dumps(payload).encode("utf-8"), "application/json")
            return

        if parsed.path == "/api/render":
            img = render_city(city, width=width, height=height, azimuth=az, elevation=el,
                              hud=hud, fit=fit, supersample=1)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            fname = f"{city.preset.id}_s{city.stats.seed}.png" if "download" in qs else None
            self._send(buf.getvalue(), "image/png", filename=fname)
            return

        if parsed.path == "/api/export.glb":
            data = build_glb_bytes(city)
            self._send(data, "model/gltf-binary", filename=f"{city.preset.id}_s{city.stats.seed}.glb")
            return

        if parsed.path == "/api/export.zip":
            self._send(build_obj_zip(city), "application/zip",
                       filename=f"{city.preset.id}_s{city.stats.seed}.zip")
            return

        if parsed.path == "/api/export.obj":
            mtl_name = f"{city.preset.id}_s{city.stats.seed}.mtl"
            obj_text, _ = build_obj_mtl_strings(city, mtl_name)
            self._send(obj_text.encode("utf-8"), "text/plain; charset=utf-8", filename=f"{city.preset.id}_s{city.stats.seed}.obj")
            return

        if parsed.path == "/api/export.mtl":
            mtl_name = f"{city.preset.id}_s{city.stats.seed}.mtl"
            _, mtl_text = build_obj_mtl_strings(city, mtl_name)
            self._send(mtl_text.encode("utf-8"), "text/plain; charset=utf-8", filename=mtl_name)
            return


def create_studio_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create the local citymesh studio HTTP server."""
    return ThreadingHTTPServer((host, port), _StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Launch the interactive citymesh studio web server."""
    server = create_studio_server(host, port)
    print(f"citymesh studio running at http://{host}:{server.server_address[1]}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
