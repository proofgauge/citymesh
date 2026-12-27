"""Check the binary data behind a Citymesh GLB header."""

import json
import struct

import numpy as np
import pytest

from citymesh import CityParams, export_glb, generate_city, validate_glb
from citymesh.exporter import build_glb_bytes


@pytest.fixture(scope="module")
def sample():
    return build_glb_bytes(generate_city(CityParams(grid_size=2, seed=91)))


def repack(data, doc):
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    tail = data[20 + struct.unpack_from("<I", data, 12)[0] :]
    return (
        struct.pack("<4sIII4s", b"glTF", 2, 20 + len(header) + len(tail), len(header), b"JSON")
        + header
        + tail
    )


def test_truncated_bin_header_is_reported_as_value_error(sample):
    size = 24 + struct.unpack_from("<I", sample, 12)[0]
    cut = bytearray(sample[:size])
    struct.pack_into("<I", cut, 8, size)
    with pytest.raises(ValueError, match="BIN header"):
        validate_glb(bytes(cut))


@pytest.mark.parametrize(
    "part,field,value",
    [
        ("bufferViews", "byteLength", -1),
        ("bufferViews", "byteOffset", -4),
        ("bufferViews", "byteStride", 8),
        ("accessors", "count", 10**12),
        ("accessors", "count", True),
        ("accessors", "bufferView", 100000),
        ("accessors", "byteOffset", 2),
        ("accessors", "min", [1, 2]),
        ("accessors", "max", [-99, 0, 0]),
        ("buffers", "byteLength", 1),
    ],
)
def test_bad_geometry_metadata(sample, part, field, value):
    doc = validate_glb(sample)
    doc[part][0][field] = value
    with pytest.raises(ValueError):
        validate_glb(repack(sample, doc))


@pytest.mark.parametrize(
    "field,fmt,value,reason",
    [
        ("indices", "<I", 2**32 - 1, "indices"),
        ("POSITION", "<f", float("nan"), "Non-finite"),
        ("NORMAL", "<f", float("inf"), "Non-finite"),
    ],
)
def test_corrupt_binary_even_with_an_unchanged_header(sample, field, fmt, value, reason):
    doc = validate_glb(sample)
    prim = doc["meshes"][0]["primitives"][0]
    idx = prim["indices"] if field == "indices" else prim["attributes"][field]
    acc = doc["accessors"][idx]
    view = doc["bufferViews"][acc["bufferView"]]
    blob = 28 + struct.unpack_from("<I", sample, 12)[0]
    edited = bytearray(sample)
    struct.pack_into(fmt, edited, blob + view["byteOffset"] + acc["byteOffset"], value)
    with pytest.raises(ValueError, match=reason):
        validate_glb(bytes(edited))


def test_bad_source_rejected_before_replacing_existing_glb(tmp_path):
    city = generate_city(CityParams(grid_size=2, seed=3))
    path = export_glb(city, tmp_path / "city.glb")
    original = path.read_bytes()
    mesh = next(m for m in city.primitives.values() if m.triangle_count)
    mesh.indices = mesh.indices.astype(np.int64)
    mesh.indices[0, 0] = -1
    with pytest.raises(ValueError, match="indices"):
        export_glb(city, path)
    assert path.read_bytes() == original
