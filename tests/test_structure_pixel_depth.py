"""Independent controls for structure-only depth preview (Python opt-in)."""
import warnings
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image, ImageDraw

from citymesh import CityParams, generate_city, get_preset, raster, render_city, renderer
from citymesh.exporter import build_glb_bytes
from citymesh.generator import GROUND_MATERIALS, CityMesh, CityStats, ShadowFootprint, _MeshBuilder


def _simple():
    p = get_preset('tokyo-shinjuku')
    mb = _MeshBuilder()
    mb.add_quad('ground', (-9.0, 0.0, 9.0), (9.0, 0.0, 9.0), (9.0, 0.0, -9.0), (-9.0, 0.0, -9.0))
    mb.add_box(0.0, 0.0, 0.3, 6.0, 5.0, 10.0, 'wall_a', top_mat='roof')
    mb.add_window_bands(0.0, 0.0, 0.3, 6.0, 5.0, 10.0, 'window_lit')
    buckets = mb.build_buckets(p.palette)
    pts = np.concatenate([b.positions for b in buckets.values()])
    stats = CityStats(p.id, 101, 1, sum((b.vertex_count for b in buckets.values())), sum((b.triangle_count for b in buckets.values())), 1, 0, 0, 1, tuple(pts.min(0).tolist()), tuple(pts.max(0).tolist()))
    return CityMesh(p, CityParams(preset=p.id, seed=101), p.default_time, dict(p.palette), buckets, [ShadowFootprint(0.0, 0.0, 6.0, 5.0, 10.0)], stats)


def test_true_reciprocal_depth_and_constant_plane_tie_against_analytic_control():
    p = np.array([[[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]], [[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]], [[4.0, 4.0], [4.0, 7.0], [7.0, 4.0]], [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]])
    z = np.array([[1.0, 5.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [1.0, 1.0, 1.0]])
    c = np.array([[200, 2, 3], [4, 5, 230], [6, 220, 8], [250, 0, 0]], np.uint8)
    bg = Image.new('RGB', (8, 8), (12, 12, 12))
    actual = np.asarray(raster.rasterize_pixel_depth(bg, p, z, z.mean(1), c))
    expected = np.asarray(bg).copy()
    for y in range(8):
        for x in range(8):
            best = 0.0
            for i in np.argsort(-z.mean(1), kind='mergesort'):
                mat = np.vstack((p[i].T, np.ones(3)))
                if abs(np.linalg.det(mat)) < 1e-12:
                    continue
                w = np.linalg.solve(mat, [x + 0.5, y + 0.5, 1.0])
                if np.any(w < -1e-12):
                    continue
                inv = float(w @ (1.0 / z[i]))
                if inv >= best:
                    expected[y, x] = c[i]
                    best = inv
    np.testing.assert_array_equal(actual, expected)
    pp = np.array([[[19, 11], [-2, 8], [16, -5]], [[12, -3], [23, 0], [10, 23]]], float) / 2.0
    zz = np.full((2, 3), 3.0)
    bg = Image.new('RGB', (9, 7))
    for limit in (65536, 11):
        with patch.object(raster, 'MAX_TILE_SAMPLES', limit):
            tied = np.asarray(raster.rasterize_pixel_depth(bg, pp, zz, zz.mean(1), c[:2]))
        np.testing.assert_array_equal(tied[0, 6], c[1])
    with patch.object(raster, 'MAX_TILE_SAMPLES', 11):
        tiled = raster.rasterize_pixel_depth(Image.new('RGB', (8, 8), (12, 12, 12)), p, z, z.mean(1), c)
    np.testing.assert_array_equal(tiled, actual)


def test_projected_near_plane_work_and_malformed_array_guards():
    p = np.array([[[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]]])
    z = np.ones((1, 3))
    av = z.mean(1)
    c = np.array([[255, 0, 0]], np.uint8)
    bg = Image.new('RGB', (8, 8))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        for depth in (0.0, 0.5, np.nextafter(0.5, 0.0)):
            with pytest.raises(ValueError):
                raster.rasterize_pixel_depth(bg, p, np.full_like(z, depth), av, c)
        for i in range(4):
            args = [p, z, av, c]
            args[i] = np.ma.array(args[i], mask=True)
            with pytest.raises(ValueError):
                raster.rasterize_pixel_depth(bg, *args)
        for pp, zz in ((p + 1000000000.0, z), (p + 1j, z), (p, z * np.inf), (p, z.astype(bool))):
            with pytest.raises(ValueError):
                raster.rasterize_pixel_depth(bg, pp, zz, av, c)
        if np.finfo(np.longdouble).max > np.finfo(np.float64).max:
            with pytest.raises(ValueError):
                raster.rasterize_pixel_depth(bg, p, np.full(z.shape, np.finfo(np.longdouble).max, dtype=np.longdouble), av, c)
        with patch.object(raster, 'MAX_BOUNDING_SAMPLES', 1), pytest.raises(ValueError):
            raster.rasterize_pixel_depth(bg, p, z, av, c)
        assert not seen
    a = raster.rasterize_pixel_depth(bg, p, np.full_like(z, np.nextafter(0.5, np.inf)), av, c)
    assert np.count_nonzero(np.asarray(a)[:, :, 0]) > 0
    for pp in (p * 0, p + 1000000.0):
        np.testing.assert_array_equal(raster.rasterize_pixel_depth(bg, pp, z, av, c), bg)


def test_optin_preflight_before_sky_and_shadow_work():
    city = _simple()
    wall = city.primitives['wall_a']
    masked = np.ma.array(wall.positions.copy(), mask=False)
    masked.data[0, 0] = np.nan
    masked.mask[0, 0] = True
    bad_normal = wall.normals.copy()
    bad_normal[0, 0] = np.nan
    with warnings.catch_warnings(record=True) as seen, patch.object(renderer, '_sky_gradient', side_effect=AssertionError('invalid allocation')) as bg:
        warnings.simplefilter('always')
        for extra in ({'width': 0}, {'width': 1921}, {'height': True}, {'height': 1.5}, {'width': 1920, 'height': 1080, 'supersample': 2}, {'supersample': 3}, {'azimuth': np.complex128(1 + 2j)}, {'elevation': np.array(5.0)}, {'azimuth': np.ma.masked}, {'azimuth': True}, {'elevation': float('inf')}, {'structure_pixel_depth': 'yes'}):
            with pytest.raises(ValueError):
                render_city(city, **{'width': 120, 'height': 90, 'structure_pixel_depth': True, **extra})
        for other in (replace(city, stats=replace(city.stats, bounds_min=(1j, 0.0, 0.0))), replace(city, stats=replace(city.stats, bounds_max=city.stats.bounds_min)), replace(city, shadows=[replace(city.shadows[0], cx=1e+20)]), replace(city, materials={**city.materials, 'wall_a': replace(city.materials['wall_a'], color=(1j, 0.0, 0.0))})):
            with pytest.raises(ValueError):
                render_city(other, width=120, height=90, structure_pixel_depth=True)
        for field, buffer in (('positions', masked), ('positions', wall.positions.astype(np.float16)), ('normals', bad_normal), ('indices', wall.indices.astype(float)), ('indices', wall.indices.astype(np.int64) - 1)):
            other = replace(city, primitives={**city.primitives, 'wall_a': replace(wall, **{field: buffer})})
            with pytest.raises(ValueError):
                render_city(other, width=120, height=90, structure_pixel_depth=True)
        for name in ('MAX_MESH_VERTICES', 'MAX_MESH_TRIANGLES', 'MAX_PRIMITIVES', 'MAX_SHADOWS'):
            with patch.object(raster, name, 0), pytest.raises(ValueError):
                render_city(city, width=120, height=90, structure_pixel_depth=True)
        bg.assert_not_called()
        assert not seen


def test_generated_decal_window_triangles_are_not_lost_to_wall_average_depth():
    city = _simple()
    w, h, az, el = (240, 180, 32.0, 12.0)
    captured = {}

    def collect(bg, p, z, mean, rgb):
        captured.update(bg=bg.copy(), p=p, z=z, mean=mean, rgb=rgb)
        return raster.rasterize_pixel_depth(bg, p, z, mean, rgb)
    polygons = []
    original_draw = ImageDraw.Draw

    def recording_draw(*args, **kwargs):
        draw = original_draw(*args, **kwargs)
        poly = draw.polygon

        def record(coords, **kwargs):
            polygons.append((list(coords), kwargs.get('fill')))
            return poly(coords, **kwargs)
        draw.polygon = record
        return draw
    with patch.object(renderer.ImageDraw, 'Draw', recording_draw):
        old = render_city(city, width=w, height=h, azimuth=az, elevation=el, hud=False, supersample=1)
    with patch.object(renderer, 'rasterize_pixel_depth', collect):
        new = render_city(city, width=w, height=h, azimuth=az, elevation=el, hud=False, supersample=1, structure_pixel_depth=True)
    assert old.tobytes() != new.tobytes()
    assert len(captured['p']) == 20
    order = np.argsort(-captured['mean'], kind='mergesort')
    for (legacy_xy, legacy_rgba), i in zip(polygons[-20:], order, strict=True):
        assert legacy_xy == captured['p'][i].ravel().tolist()
        assert legacy_rgba == tuple((int(x) for x in captured['rgb'][i])) + (255,)
    is_window = np.arange(20) >= 8
    colors = np.where(is_window[:, None], np.array([0, 255, 0], np.uint8), np.array([255, 0, 0], np.uint8))
    p, z, mean = (captured['p'], captured['z'], captured['mean'])
    bg = Image.new('RGB', (w, h))
    union = np.asarray(raster.rasterize_pixel_depth(bg, p[is_window], z[is_window], mean[is_window], colors[is_window]))[:, :, 1] > 0
    visible = np.asarray(raster.rasterize_pixel_depth(bg, p, z, mean, colors))[:, :, 1] > 0
    np.testing.assert_array_equal(union, visible)
    painter = bg.copy()
    draw = ImageDraw.Draw(painter, 'RGBA')
    for i in np.argsort(-mean, kind='mergesort'):
        draw.polygon(p[i].ravel().tolist(), fill=tuple((int(x) for x in colors[i])) + (255,))
    old_visible = np.asarray(painter)[:, :, 1] > 0
    core = visible.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            core &= np.roll(np.roll(visible, dy, axis=0), dx, axis=1)
    core[[0, -1], :] = False
    core[:, [0, -1]] = False
    assert np.count_nonzero(core & ~old_visible) > 20
    ground = replace(city, primitives={k: v for k, v in city.primitives.items() if k in GROUND_MATERIALS})
    a = render_city(ground, width=w, height=h, azimuth=az, elevation=el, hud=False, supersample=1)
    b = render_city(ground, width=w, height=h, azimuth=az, elevation=el, hud=False, supersample=1, structure_pixel_depth=True)
    assert a.tobytes() == b.tobytes() == captured['bg'].tobytes()

@pytest.mark.parametrize('preset', ['tokyo-shinjuku', 'kyoto-machiya', 'manhattan-midtown', 'cyberpunk-neon', 'european-oldtown'])

def test_civilian_default_path_and_geometry_are_unchanged(preset):
    city = generate_city(CityParams(preset=preset, seed=17, grid_size=2))
    raw = build_glb_bytes(city)
    a = render_city(city, width=160, height=120, supersample=1)
    b = render_city(city, width=160, height=120, supersample=1, structure_pixel_depth=False)
    c = render_city(city, width=160, height=120, supersample=1, structure_pixel_depth=True)
    assert a.tobytes() == b.tobytes()
    assert c.size == a.size
    assert build_glb_bytes(city) == raw
