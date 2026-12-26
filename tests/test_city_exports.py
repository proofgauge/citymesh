"""Public export paths, companion files and lossless geometry."""

import io
import os
import threading
import urllib.request
import zipfile
from dataclasses import replace

import numpy as np
import pytest

from citymesh import (
    PRESETS,
    CityParams,
    build_obj_zip,
    export_city,
    export_obj_mtl,
    generate_city,
    validate_glb,
)
from citymesh.cli import main
from citymesh.exporter import build_glb_bytes, build_obj_mtl_strings
from citymesh.studio import create_studio_server


@pytest.mark.parametrize("preset", PRESETS)
def test_obj_matches_each_float32_vertex_and_normal(preset):
    city = generate_city(CityParams(preset=preset, seed=101, grid_size=3))
    model, library = build_obj_mtl_strings(city, "block.mtl")
    groups = {}
    offset = 1
    for line in model.splitlines():
        if line.startswith("usemtl "):
            name = line.split()[1]
            assert "newmtl " + name + "\n" in library
            groups[name] = vertices, normals, triangles = [], [], []
        elif line.startswith("v "):
            vertices.append(line.split()[1:])
        elif line.startswith("vn "):
            normals.append(line.split()[1:])
        elif line.startswith("f "):
            pair = [v.split("//") for v in line.split()[1:]]
            assert all(a == b for a, b in pair)
            triangles.append([int(a) for a, b in pair])
    assert sum(len(f) for _, _, f in groups.values()) == city.stats.triangle_count
    for key, (vertices, normals, triangles) in groups.items():
        part = city.primitives[key]
        np.testing.assert_array_equal(np.asarray(vertices, dtype=np.float32), part.positions)
        np.testing.assert_array_equal(np.asarray(normals, dtype=np.float32), part.normals)
        np.testing.assert_array_equal(np.asarray(triangles) - offset, part.indices)
        offset += part.vertex_count


def test_glb_contains_replayable_settings():
    city = generate_city(CityParams("kyoto-machiya", 13, 2, .92, 1.15, "night"))
    data = build_glb_bytes(city)
    meta = validate_glb(data)["asset"]["extras"]
    params = CityParams(**{name: meta[name] for name in CityParams.__dataclass_fields__})
    assert build_glb_bytes(generate_city(params)) == data


@pytest.mark.parametrize("kwargs", [dict(grid_size=3.2), dict(seed=True), dict(height_scale=np.nan),
                                     dict(density=np.inf), dict(time_of_day="winter")])
def test_reject_ambiguous_generation_parameters(kwargs):
    with pytest.raises(ValueError):
        generate_city(CityParams(**kwargs))


def test_cli_infers_pair_and_preserves_preexisting_mtl(tmp_path):
    args = ["export", "--preset", "kyoto-machiya", "--grid", "2", "-o", str(tmp_path / "city.obj")]
    library = tmp_path / "city.mtl"
    library.write_bytes(b"old")
    assert main(args) == 2
    assert list(tmp_path.iterdir()) == [library]
    assert library.read_bytes() == b"old"
    assert main([*args, "--force", "--format", "glb"]) == 2
    assert main([*args, "--force"]) == 0
    assert not (tmp_path / "city.glb").exists()
    assert "mtllib city.mtl" in (tmp_path / "city.obj").read_text(encoding="utf-8")
    assert "newmtl" in library.read_text(encoding="utf-8")


def test_combined_export_rolls_back_on_last_rename(tmp_path, monkeypatch):
    old = {tmp_path / f"block.{ext}": ext.encode() for ext in ("glb", "obj", "mtl")}
    for path, payload in old.items():
        path.write_bytes(payload)
    replace_file = os.replace

    def fail_once(src, dst):
        if dst.suffix == ".mtl":
            raise OSError("injected failure")
        replace_file(src, dst)

    monkeypatch.setattr(os, "replace", fail_once)
    city = generate_city(CityParams(grid_size=2))
    with pytest.raises(OSError, match="injected failure"):
        export_city(city, tmp_path / "block", fmt="both")
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == old


@pytest.mark.parametrize("damage", ["normal", "index", "zero", "material"])
def test_obj_and_glb_reject_corrupt_mesh_before_writing(tmp_path, damage):
    city = generate_city(CityParams(grid_size=2))
    name, part = next((n, m) for n, m in city.primitives.items() if m.triangle_count)
    if damage == "normal":
        part.normals[0] = 0
    elif damage == "index":
        part.indices[0, 0] = part.vertex_count
    elif damage == "zero":
        part.indices[0] = 0
    else:
        city.materials[name] = replace(city.materials[name], metallic=np.nan)
    with pytest.raises(ValueError):
        export_obj_mtl(city, tmp_path / "city.obj")
    with pytest.raises(ValueError):
        build_glb_bytes(city)
    assert not list(tmp_path.iterdir())


def test_studio_zip_matches_individual_downloads():
    with create_studio_server("127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def fetch(ext):
            base = f"http://127.0.0.1:{server.server_port}/api/export.{ext}"
            with urllib.request.urlopen(base + "?preset=kyoto-machiya&seed=101&grid=2", timeout=10) as r:
                return r.read()

        try:
            data = fetch("zip")
            assert data == build_obj_zip(generate_city(CityParams("kyoto-machiya", 101, 2)))
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                assert archive.namelist() == ["kyoto-machiya_s101.obj", "kyoto-machiya_s101.mtl"]
                for ext in ("obj", "mtl"):
                    assert archive.read("kyoto-machiya_s101." + ext) == fetch(ext)
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("command", ["render", "sheet", "demo"])
def test_preview_refuses_to_replace_a_mesh_even_with_force(tmp_path, command):
    path = tmp_path / "city.obj"
    path.write_bytes(b"old")
    assert main([command, "--force", "-o", str(path)]) == 2
    assert path.read_bytes() == b"old"


def test_gif_timing(tmp_path):
    from PIL import Image

    from citymesh import render_demo_gif
    out = render_demo_gif(tmp_path / "demo.gif", width=160, height=100, preset_ids=("kyoto-machiya",),
                          frames_per_preset=6, fps=24)
    with Image.open(out) as img:
        assert img.n_frames == 6
        total = 0
        for i in range(img.n_frames):
            img.seek(i)
            total += img.info["duration"]
        assert total == 250
