"""A fitted camera must work for the full turntable and for a static download."""

import io
import json
import shutil
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from citymesh import CityParams, generate_city, render_city, render_demo_gif, renderer, studio
from citymesh.cli import main
from citymesh.presets import get_lighting


@pytest.fixture(scope="module")
def towers():
    return generate_city(CityParams("tokyo-shinjuku", seed=101, grid_size=2, height_scale=2.5))


@pytest.mark.parametrize(("w", "h", "hud", "elevation", "ss"), [
    (320, 180, True, 31, 1), (180, 320, False, 12, 2), (192, 128, True, 75, 1),
])
def test_full_rotation_with_a_fixed_lens_and_clear_margins(towers, monkeypatch, w, h, hud, elevation, ss):
    # Read the actual submitted triangles, independently of the fitting equations.
    projected, lens = [], []
    polygon = ImageDraw.ImageDraw.polygon
    fit = renderer._fit_orbit

    def collect(draw, xy, *args, **kwargs):
        if draw.mode in ("RGB", "RGBA") and len(xy) == 6:
            projected.append(xy)
        return polygon(draw, xy, *args, **kwargs)

    def record(*args):
        lens.append(fit(*args))
        return lens[-1]

    monkeypatch.setattr(ImageDraw.ImageDraw, "polygon", collect)
    monkeypatch.setattr(renderer, "_fit_orbit", record)
    bottom = (h - renderer._hud_height(w, h)) if hud else h
    for az in (0, 38, 94, 182, 255, 317):
        projected.clear()
        render_city(towers, width=w, height=h, azimuth=az, elevation=elevation,
                    supersample=ss, hud=hud, fit=True)
        assert projected
        points = np.asarray(projected).reshape(-1, 2) / ss
        assert np.all(points >= np.array([w, bottom]) * 0.04 - 0.001)
        assert np.all(points <= np.array([w, bottom]) * 0.96 + 0.001)
    assert len(lens) == 6 and len(set(lens)) == 1


def test_shadows_darken_the_deck_but_never_the_sky(towers):
    options = dict(width=320, height=180, supersample=1, hud=False, fit=True)
    light = get_lighting(towers.time_of_day)
    sky = np.asarray(renderer._sky_gradient(320, 180, light.sky_top, light.sky_horizon))
    shadowed = np.asarray(render_city(towers, **options))
    unlit = np.asarray(render_city(replace(towers, shadows=[]), **options))
    changes = np.any(shadowed != unlit, axis=2)
    assert changes.any()
    assert not np.any(changes & np.all(unlit == sky, axis=2))


@pytest.mark.parametrize(("w", "h"), [(120, 72), (160, 100), (320, 180), (480, 270), (540, 960)])
def test_small_and_vertical_hud_never_overprints_text(towers, monkeypatch, w, h):
    boxes = []
    original = ImageDraw.ImageDraw.text

    def record(draw, pos, text, **kwargs):
        boxes.append(draw.textbbox(pos, text, font=kwargs["font"]))
        original(draw, pos, text, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    renderer._draw_hud(Image.new("RGB", (w, h)), towers)
    if w < 144:
        assert not boxes
        return
    assert len(boxes) >= 2
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        assert 0 <= x0 < x1 <= w and h - renderer._hud_height(w, h) <= y0 < y1 <= h
        for a, b, c, d in boxes[:i]:
            assert x1 <= a or x0 >= c or y1 <= b or y0 >= d


def test_cli_and_studio_share_the_fitted_clean_png(tmp_path):
    target = tmp_path / "tower.png"
    args = ["render", "--seed", "101", "--grid", "2", "--height-scale", "2.5", "--width", "320",
            "--height", "180", "--supersample", "1", "--fit", "--no-hud", "-o", str(target)]
    assert main(args) == 0
    query = "/api/render?seed=101&grid=2&height=2.5&w=320&h=180&fit=1&hud=0"
    downloads = []

    def check(data, content_type, *, filename):
        assert content_type == "image/png"
        downloads.append(filename)
        assert target.read_bytes() == data
        with Image.open(io.BytesIO(data)) as preview:
            assert preview.size == (320, 180)

    for suffix in ("", "&download=1"):
        studio._StudioHandler.do_GET(SimpleNamespace(path=query + suffix, _send=check))
    assert downloads == [None, "tokyo-shinjuku_s101.png"]


@pytest.mark.parametrize("query", ["w=0", "h=1921", "w=1920&h=1920", "hud=no", "fit=2"])
def test_invalid_studio_size_or_flags_stop_before_generation(query, monkeypatch):
    monkeypatch.setattr(studio, "generate_city", lambda *_: pytest.fail("generated a mesh"))
    responses = []

    def receive(data, content_type, *, status):
        responses.append((status, json.loads(data)))

    studio._StudioHandler.do_GET(SimpleNamespace(path="/api/render?" + query, _send=receive))
    assert responses[0][0] == 400
    assert responses[0][1]["error"]


def test_fitted_gif_keeps_timing(tmp_path):
    path = render_demo_gif(tmp_path / "orbit.gif", width=240, height=135, fps=24, fit=True, hud=False,
                           preset_ids=("kyoto-machiya",), frames_per_preset=4)
    with Image.open(path) as saved:
        assert saved.size == (240, 135) and saved.n_frames == 4
        delays = []
        for i in range(saved.n_frames):
            saved.seek(i)
            delays.append(saved.info["duration"])
        assert delays == [40, 40, 50, 40]


@pytest.mark.skipif(not shutil.which("node"), reason="optional Node.js Studio check")
def test_studio_frame_settings_reach_the_png_and_survive_late_errors():
    script = studio.STUDIO_HTML.split("<script>")[1].split("</script>")[0]
    controls = r"""
const assert = require("node:assert/strict");
const fields = {}, timers = new Map(), decodes = [];
const field = id => fields[id] ??= {
  value:id==="size" ? "960x600" : "", checked:id==="hud", validity:{valid:true},
  get valueAsNumber(){return +this.value;},
  addEventListener(k, f){this[k]=f;}, dispatchEvent(e){this[e.type]();},
  removeAttribute(k){delete this[k];}, appendChild(opt){this.value=opt.value;},
  decode(){return new Promise((resolve,reject)=>decodes.push({resolve,reject}));}
};
const context = {
  document:{getElementById:field, createElement:()=>({})},
  Event:class {constructor(type){this.type=type;}}, URLSearchParams,
  setTimeout(fn,ms){timers.set(fn,ms); return fn;}, clearTimeout(fn){timers.delete(fn);},
  async fetch(path){
    const preset={id:"tokyo-shinjuku",default_seed:101,default_grid:2,default_time:"dusk",
                  density:0.92,camera_azimuth:38,camera_elevation:31};
    return {ok:true,json:async()=>path==="/api/presets" ? [preset] :
            {vertex_count:1000,triangle_count:300,building_count:10,tree_count:0,lamp_count:4}};
  }
};
function render(){
  assert.equal(timers.size,1);
  const fn = timers.keys().next().value;
  timers.delete(fn); fn();
}
const wait = ()=>new Promise(setImmediate);
(async()=>{
  require("node:vm").runInNewContext(require("node:fs").readFileSync(0,"utf8"),context);
  await wait();
  render();
  field("size").value="1080x1920";
  field("hud").checked=false;
  field("fit").checked=true;
  field("seed").value="2e2";
  field("seed").input();
  const download = field("dlPng").href;
  assert.match(download,/seed=200&/);
  assert.match(download,/w=1080&h=1920&fit=1&hud=0&download=1/);
  assert.ok(!field("dlGlb").href.includes("fit="));
  render();
  assert.equal(download,field("preview").src+"&download=1");
  decodes.shift().reject();
  await wait();
  assert.ok(field("preview").src);
  decodes.shift().reject();
  await wait();
  assert.equal(field("retry").hidden,false);
  field("retry").click(); render(); decodes.shift().resolve(); await wait();
  assert.ok(field("retry").hidden && field("preview").src);
  field("seed").validity.valid=false;
  field("seed").input();
  assert.ok(!field("dlPng").href && !field("dlGlb").href && !field("preview").src);
})().catch(e=>{console.error(e);process.exitCode=1;});
"""
    subprocess.run(["node", "-e", controls], input=script, text=True, check=True, timeout=30)
