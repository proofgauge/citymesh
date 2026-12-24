"""Reproduce the synthetic civilian window-visibility comparisons.

All geometry is the repository's own generated source; no external model,
image, server or network. The cropped first block is reconstructed from
actual generated building buckets with an explicitly neutral ground frame.
The full 2x2 source district uses its untouched streets and ground.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from citymesh import CityParams, generate_city, get_preset, raster, render_city, renderer
from citymesh.exporter import build_glb_bytes
from citymesh.generator import GROUND_MATERIALS, CityMesh, CityStats, ShadowFootprint, _MeshBuilder


def make_simple():
    p = get_preset('tokyo-shinjuku')
    mb = _MeshBuilder()
    mb.add_quad('ground', (-9.0, 0.0, 9.0), (9.0, 0.0, 9.0), (9.0, 0.0, -9.0), (-9.0, 0.0, -9.0))
    mb.add_box(0.0, 0.0, 0.3, 6.0, 5.0, 10.0, 'wall_a', top_mat='roof')
    mb.add_window_bands(0.0, 0.0, 0.3, 6.0, 5.0, 10.0, 'window_lit')
    buckets = mb.build_buckets(p.palette)
    pts = np.concatenate([b.positions for b in buckets.values()])
    st = CityStats(p.id, 101, 1, sum((b.vertex_count for b in buckets.values())), sum((b.triangle_count for b in buckets.values())), 1, 0, 0, 1, tuple(pts.min(0).tolist()), tuple(pts.max(0).tolist()))
    return CityMesh(p, CityParams(preset=p.id, seed=101), p.default_time, dict(p.palette), buckets, [ShadowFootprint(0.0, 0.0, 6.0, 5.0, 10.0)], st)


def make_actual_block():
    import citymesh.generator as g
    p = get_preset('tokyo-shinjuku')
    orig = g._build_building
    records = []

    def capture(mb, preset, cx, cz, y0, w, d, h, rng):
        before = {k: len(v) for k, v in mb._pos.items()}
        start = len(mb.shadows)
        orig(mb, preset, cx, cz, y0, w, d, h, rng)
        spans = {k: (before.get(k, 0), len(v)) for k, v in mb._pos.items() if len(v) > before.get(k, 0)}
        records.append((cx, cz, spans, start, len(mb.shadows)))
    with patch.object(g, '_build_building', capture):
        city = generate_city(CityParams(preset=p.id, seed=101, grid_size=2, density=1.0, height_scale=0.7))
    chosen = records[:4]
    buckets = {}
    for key in city.primitives:
        if key in GROUND_MATERIALS:
            continue
        oldb = city.primitives[key]
        spans = [r[2][key] for r in chosen if key in r[2]]
        if not spans:
            continue
        pos = np.concatenate([oldb.positions[a:b] for a, b in spans])
        norm = np.concatenate([oldb.normals[a:b] for a, b in spans])
        buckets[key] = g.MeshBucket(pos, norm, np.arange(len(pos), dtype=np.uint32).reshape(-1, 3))
    pts = np.concatenate([b.positions for b in buckets.values()])
    lo = pts.min(0)
    hi = pts.max(0)
    mb = _MeshBuilder()
    pad = 7.0
    x0 = float(lo[0] - pad)
    x1 = float(hi[0] + pad)
    z0 = float(lo[2] - pad)
    z1 = float(hi[2] + pad)
    mb.add_quad('ground', (x0, 0.0, z1), (x1, 0.0, z1), (x1, 0.0, z0), (x0, 0.0, z0))
    ground = mb.build_buckets(p.palette)
    buckets = {**ground, **buckets}
    pts = np.concatenate([b.positions for b in buckets.values()])
    st = replace(city.stats, grid_size=1, block_count=1, building_count=4, vertex_count=sum((b.vertex_count for b in buckets.values())), triangle_count=sum((b.triangle_count for b in buckets.values())), bounds_min=tuple(pts.min(0).tolist()), bounds_max=tuple(pts.max(0).tolist()))
    shadows = [x for r0 in chosen for x in city.shadows[r0[3]:r0[4]]]
    return (replace(city, primitives=buckets, stats=st, shadows=shadows), city)


def labels(city, w, h, azimuth, elevation):
    bmin = np.asarray(city.stats.bounds_min, dtype=np.float32)
    bmax = np.asarray(city.stats.bounds_max, dtype=np.float32)
    center = np.array([(bmin[0] + bmax[0]) * 0.5, max(2.0, bmax[1] * 0.24), (bmin[2] + bmax[2]) * 0.5], np.float32)
    az = math.radians(azimuth)
    el = math.radians(max(12.0, min(75.0, elevation)))
    span = float(max(bmax[0] - bmin[0], bmax[2] - bmin[2]))
    dist = span * 1.24 + float(bmax[1]) * 0.48
    cam = center + np.array([dist * math.cos(el) * math.sin(az), dist * math.sin(el), dist * math.cos(el) * math.cos(az)], np.float32)
    fwd = center - cam
    fwd /= np.linalg.norm(fwd)
    ls = []
    zz = []
    for name, b in city.primitives.items():
        if name in GROUND_MATERIALS:
            continue
        pts = b.positions[b.indices]
        norm = b.normals[b.indices[:, 0]]
        c = (pts[:, 0] + pts[:, 1] + pts[:, 2]) / 3.0
        z = np.stack([(pts[:, k] - cam) @ fwd for k in range(3)], axis=1)
        sel = (np.sum(norm * (cam - c), axis=1) > 0) & (z > 0.5).all(1)
        ls.extend([name] * int(sel.sum()))
        zz.append(z[sel])
    return (np.asarray(ls), np.concatenate(zz))


def erode(m):
    x = m.copy()
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            x &= np.roll(np.roll(m, di, axis=0), dj, axis=1)
    x[[0, -1], :] = False
    x[:, [0, -1]] = False
    return x


def measure(city, desc, W, H, az, el, ss):
    a = render_city(city, width=W, height=H, azimuth=az, elevation=el, hud=False, supersample=ss)
    d = {}

    def capture(backdrop, p, z, mean, rgb):
        d.update(backdrop=backdrop.copy(), p=p, z=z, mean=mean, rgb=rgb)
        return raster.rasterize_pixel_depth(backdrop, p, z, mean, rgb)
    glb = build_glb_bytes(city)
    st = time.process_time()
    with patch.object(renderer, 'rasterize_pixel_depth', capture):
        b = render_city(city, width=W, height=H, azimuth=az, elevation=el, hud=False, supersample=ss, structure_pixel_depth=True)
    cpu = time.process_time() - st
    assert build_glb_bytes(city) == glb
    raww, rawh = (W * ss, H * ss)
    ground = replace(city, primitives={k: v for k, v in city.primitives.items() if k in GROUND_MATERIALS})
    g = render_city(ground, width=raww, height=rawh, azimuth=az, elevation=el, hud=False, supersample=1)
    assert g.tobytes() == d['backdrop'].tobytes()
    names, z = labels(city, raww, rawh, az, el)
    assert len(names) == len(d['p']), (len(names), len(d['p']))
    print('independent project z maxdiff', float(np.max(np.abs(z - d['z']))), flush=True)
    assert np.allclose(z, d['z'], rtol=1e-06, atol=2e-05)
    wins = np.isin(names, ['window_lit', 'window_cool'])
    c = np.where(wins[:, None], np.array([0, 255, 0], np.uint8), np.array([255, 0, 0], np.uint8))
    bg = Image.new('RGB', (raww, rawh))
    label_new = np.asarray(raster.rasterize_pixel_depth(bg, d['p'], d['z'], d['mean'], c))
    label_old = bg.copy()
    drawer = ImageDraw.Draw(label_old, 'RGBA')
    order = np.argsort(-d['mean'], kind='mergesort')
    for i in order:
        drawer.polygon(d['p'][i].ravel().tolist(), fill=tuple((int(x) for x in c[i])) + (255,))
    label_old = np.asarray(label_old)
    win_only = np.asarray(raster.rasterize_pixel_depth(bg, d['p'][wins], d['z'][wins], d['mean'][wins], c[wins]))[:, :, 1] > 0
    truewin = label_new[:, :, 1] > 0
    oldwin = label_old[:, :, 1] > 0
    core = erode(truewin)
    print(json.dumps(dict(scene=desc, render_size=[W, H, ss], actual_triangles=len(names), window_triangles=int(wins.sum()), ground_exact=True, GLB_sha256=hashlib.sha256(glb).hexdigest(), old_rgb_sha=hashlib.sha256(a.tobytes()).hexdigest(), new_rgb_sha=hashlib.sha256(b.tobytes()).hexdigest(), center_window_union=int(win_only.sum()), true_visible_win=int(truewin.sum()), occluded_by_other_structure=int(np.count_nonzero(win_only & ~truewin)), legacy_missed_center_window_pixels=int(np.count_nonzero(truewin & ~oldwin)), strict_interior_window_pixels=int(core.sum()), legacy_missed_interior_window_pixels=int(np.count_nonzero(core & ~oldwin)), delta_pixels=int(np.count_nonzero(np.any(np.asarray(a) != np.asarray(b), axis=-1))), cpu_s=cpu)), flush=True)
    marked = np.asarray(a).copy()
    if ss != 1:
        miss = Image.fromarray((core & ~oldwin).astype(np.uint8) * 255).resize((W, H), Image.Resampling.BOX)
        miss = np.asarray(miss) > 0
    else:
        miss = core & ~oldwin
    marked[miss] = [255, 70, 45]
    return (a, b, Image.fromarray(marked))
simple = make_simple()
block, city = make_actual_block()


def main(output):
    images = []
    for c, label, w, h, az, el, ss in ((simple, 'simple 10m box', 480, 360, 32.0, 12.0, 2), (block, 'actual first block buildings', 480, 360, 32.0, 12.0, 2), (city, 'actual 2x2 district', 480, 360, 38.0, 31.0, 1)):
        orig = render_city(c, width=96, height=72, hud=False, supersample=1)
        current = render_city(c, width=96, height=72, hud=False, supersample=1, structure_pixel_depth=False)
        assert orig.tobytes() == current.tobytes()
        print('legacy small exact', label, flush=True)
        images.append((label, measure(c, label, w, h, az, el, ss)))
    canvas = Image.new('RGB', (1440, 3 * 386), (16, 19, 24))
    draw = ImageDraw.Draw(canvas)
    for i, (label, imgs) in enumerate(images):
        for j, (im, title) in enumerate(zip(imgs, ('old average depth', 'true structure depth', 'legacy missed window core'), strict=True)):
            canvas.paste(im, (j * 480, i * 386 + 26))
            draw.text((j * 480 + 8, i * 386 + 6), label + ' | ' + title, fill=(235, 238, 244))
    buf = io.BytesIO()
    canvas.save(buf, format='PNG', optimize=True)
    raw = buf.getvalue()
    print('COMPARISON_SHA', hashlib.sha256(raw).hexdigest(), len(raw))
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(raw)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=None)
    main(parser.parse_args().output)
