"""The omitted setback cannot leave a floating decorative rooftop box."""
import struct

import numpy as np
import pytest

from citymesh import CityParams, generate_city, get_preset
from citymesh.exporter import build_glb_bytes, validate_glb
from citymesh import generator


def _assert_roof_support(roof, accent, expected_top):
    # The generated roof cap and penthouse underside rim match in Y.
    assert float(roof[:, 1].max()) == float(expected_top)
    assert float(accent[:, 1].min()) == float(expected_top)
    cap_xz = roof[roof[:, 1] == expected_top][:, [0, 2]]
    support_xz = accent[accent[:, 1] == expected_top][:, [0, 2]]
    assert len(cap_xz) == 6 and len(support_xz) >= 4
    assert np.all(support_xz >= cap_xz.min(axis=0))
    assert np.all(support_xz <= cap_xz.max(axis=0))


def _decode_positions(raw):
    doc = validate_glb(raw)
    json_len = struct.unpack_from("<I", raw, 12)[0]
    blob = raw[28 + json_len:]
    positions = {}
    for prim in doc["meshes"][0]["primitives"]:
        material = doc["materials"][prim["material"]]["name"]
        acc = doc["accessors"][prim["attributes"]["POSITION"]]
        view = doc["bufferViews"][acc["bufferView"]]
        first = view["byteOffset"] + acc.get("byteOffset", 0)
        positions[material] = np.frombuffer(blob, "<f4", count=3*acc["count"], offset=first).reshape(-1, 3)
    return positions


@pytest.mark.parametrize("seed,scale,grid", [
    (101, .35, 2), (101, 1., 2), (17, .35, 2), (101, .7, 3),
])
def test_actual_tokyo_glb_rooftop_supported(monkeypatch, seed, scale, grid):
    records = []
    original = generator._build_building

    def capture(mb, preset, cx, cz, y0, w, d, h, rng):
        materials = ("roof", "roof_accent", "window_lit", "window_cool")
        before = {name: len(mb._pos.get(name, [])) for name in materials}
        original(mb, preset, cx, cz, y0, w, d, h, rng)
        spans = {name: (before[name], len(mb._pos.get(name, []))) for name in materials}
        records.append((np.float32(y0 + h), np.float32(y0), spans))

    monkeypatch.setattr(generator, "_build_building", capture)
    city = generate_city(CityParams(preset="tokyo-shinjuku", seed=seed,
                                   grid_size=grid, density=1., height_scale=scale))
    assert len(records) == city.stats.building_count == grid*grid*4
    pos = _decode_positions(build_glb_bytes(city))
    for name, bucket in city.primitives.items():
        assert np.array_equal(pos[name], bucket.positions)
        assert np.isfinite(bucket.positions).all() and np.isfinite(bucket.normals).all()
        assert np.allclose(np.linalg.norm(bucket.normals, axis=-1), 1., atol=1e-6, rtol=0)
        assert int(bucket.indices.max()) < bucket.vertex_count
        tri = bucket.positions[bucket.indices].astype(np.float64)
        face = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        assert np.all(np.linalg.norm(face, axis=-1) > 1e-10)
        assert np.all((face[:, None, :] * bucket.normals[bucket.indices]).sum(axis=-1) > 0)
    for h, base, spans in records:
        roof = pos["roof"][slice(*spans["roof"])]
        accent = pos["roof_accent"][slice(*spans["roof_accent"])]
        _assert_roof_support(roof, accent, h)
        for name in ("window_lit","window_cool"):
            a,b = spans[name]
            if b>a:
                band=pos[name][a:b]
                assert np.all(band[:,1] >= base)
                assert np.all(band[:,1] < h)


class _FixedRandom:
    """Control just the split boundary; no extra random draws allowed."""
    def __init__(self, fraction):
        self.fraction = fraction
        self.calls = []

    def choice(self, values):
        self.calls.append("choice")
        return values[0]

    def uniform(self, low, high):
        self.calls.append(("uniform", low, high))
        return self.fraction if (low, high) == (.55, .72) else .74

    def random(self):
        self.calls.append("random")
        return .9


@pytest.mark.parametrize("fraction,tier_count", [
    (.7, 1),                      # h - first tier = exactly 3 m: omitted
    (np.nextafter(.7, 0.), 2),     # a representably larger remainder: retained
    (np.nextafter(.7, 1.), 1),
])
def test_exact_setback_threshold_keeps_nominal_height(fraction, tier_count):
    builder = generator._MeshBuilder()
    p = get_preset("tokyo-shinjuku")
    rng = _FixedRandom(fraction)
    generator._build_building(builder, p, 4., -3., .3, 6., 5., 10., rng)
    roof=np.array(builder._pos["roof"],np.float32)
    accent=np.array(builder._pos["roof_accent"],np.float32)
    _assert_roof_support(roof, accent, np.float32(10.3))
    assert len(np.unique(roof[:,1])) == tier_count
    # RNG usage and nominal shadow footprint remain the old rules.
    expected=["choice","choice",("uniform",.55,.72)]
    if tier_count==2:
        expected += [("uniform",.68,.80),("uniform",.68,.80)]
    expected += ["random"]
    assert rng.calls==expected
    shadow = builder.shadows[0]
    assert (shadow.cx,shadow.cz,shadow.w,shadow.d,shadow.h)==(4.,-3.,6.,5.,10.)
