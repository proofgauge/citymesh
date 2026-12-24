"""Comprehensive test suite for citymesh."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from citymesh import (
    CityParams,
    export_glb,
    export_obj_mtl,
    generate_city,
    get_preset,
    list_presets,
    render_city,
    render_demo_gif,
    render_proof_sheet,
    validate_glb,
)
from citymesh.cli import main as cli_main
from citymesh.exporter import build_glb_bytes
from citymesh.studio import create_studio_server


def test_six_presets_registered() -> None:
    presets = list_presets()
    ids = [p.id for p in presets]
    assert len(ids) == 6
    assert ids == [
        "tokyo-shinjuku",
        "kyoto-machiya",
        "manhattan-midtown",
        "cyberpunk-neon",
        "european-oldtown",
        "desert-oasis",
    ]
    with pytest.raises(ValueError):
        get_preset("atlantis-unknown")


@pytest.mark.parametrize(
    "preset_id",
    [
        "tokyo-shinjuku",
        "kyoto-machiya",
        "manhattan-midtown",
        "cyberpunk-neon",
        "european-oldtown",
        "desert-oasis",
    ],
)
def test_generate_city_geometry_and_normals(preset_id: str) -> None:
    city = generate_city(CityParams(preset=preset_id, grid_size=4))
    assert city.stats.vertex_count > 500
    assert city.stats.triangle_count > 200
    assert city.stats.building_count > 10
    assert city.stats.block_count == 16

    for mat_name, bucket in city.primitives.items():
        assert bucket.positions.ndim == 2 and bucket.positions.shape[1] == 3
        assert bucket.normals.shape == bucket.positions.shape
        assert bucket.indices.ndim == 2 and bucket.indices.shape[1] == 3
        assert np.all(np.isfinite(bucket.positions)), f"Non-finite positions in {mat_name}"
        norms = np.linalg.norm(bucket.normals, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4), f"Non-unit normals in {mat_name}"
        assert int(bucket.indices.max()) < bucket.vertex_count


def test_deterministic_seed() -> None:
    c1 = generate_city(CityParams(preset="tokyo-shinjuku", seed=777, grid_size=4))
    c2 = generate_city(CityParams(preset="tokyo-shinjuku", seed=777, grid_size=4))
    c3 = generate_city(CityParams(preset="tokyo-shinjuku", seed=778, grid_size=4))
    assert c1.stats == c2.stats
    assert build_glb_bytes(c1) == build_glb_bytes(c2)
    assert build_glb_bytes(c1) != build_glb_bytes(c3)


def test_glb_export_and_schema_validation(tmp_path: Path) -> None:
    city = generate_city(CityParams(preset="cyberpunk-neon", grid_size=4))
    out = export_glb(city, tmp_path / "cyberpunk.glb")
    data = out.read_bytes()
    gltf = validate_glb(data)

    assert gltf["asset"]["version"] == "2.0"
    assert gltf["asset"]["extras"]["preset"] == "cyberpunk-neon"
    prims = gltf["meshes"][0]["primitives"]
    assert len(prims) >= 8
    assert len(gltf["materials"]) == len(prims)
    assert gltf["buffers"][0]["byteLength"] > 10000


def test_obj_and_mtl_export(tmp_path: Path) -> None:
    city = generate_city(CityParams(preset="kyoto-machiya", grid_size=3))
    obj_path, mtl_path = export_obj_mtl(city, tmp_path / "kyoto.obj")
    obj_text = obj_path.read_text(encoding="utf-8")
    mtl_text = mtl_path.read_text(encoding="utf-8")

    assert f"mtllib {mtl_path.name}" in obj_text
    assert "usemtl roof" in obj_text
    assert "f 1//1 2//2 3//3" in obj_text
    assert "newmtl roof" in mtl_text
    assert "Kd " in mtl_text


def test_renderer_and_sheet_and_demo(tmp_path: Path) -> None:
    city = generate_city(CityParams(preset="european-oldtown", grid_size=4))
    img = render_city(city, width=480, height=300, hud=True, supersample=1)
    assert img.size == (480, 300)
    arr = np.asarray(img)
    assert arr.std() > 15.0

    sheet_path = render_proof_sheet(tmp_path / "sheet.png", tile_width=300, tile_height=200)
    assert sheet_path.exists() and sheet_path.stat().st_size > 20000

    gif_path = render_demo_gif(
        tmp_path / "demo.gif",
        width=240,
        height=135,
        fps=8,
        frames_per_preset=3,
        preset_ids=("tokyo-shinjuku", "desert-oasis"),
    )
    assert gif_path.exists() and gif_path.stat().st_size > 5000


def test_cli_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list"]) == 0
    out = capsys.readouterr().out
    assert "tokyo-shinjuku" in out
    assert "desert-oasis" in out

    glb_out = tmp_path / "cli_city.glb"
    assert cli_main(["export", "--preset", "manhattan-midtown", "--grid", "3", "--format", "both", "-o", str(glb_out)]) == 0
    assert glb_out.exists()
    assert glb_out.with_suffix(".obj").exists()
    assert glb_out.with_suffix(".mtl").exists()
    validate_glb(glb_out.read_bytes())

    png_out = tmp_path / "cli_preview.png"
    assert cli_main(["render", "--preset", "desert-oasis", "--grid", "3", "--width", "320", "--height", "200", "-o", str(png_out)]) == 0
    assert png_out.exists() and png_out.stat().st_size > 5000


def test_studio_http_endpoints() -> None:
    server = create_studio_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            assert b"citymesh studio" in resp.read()

        with urllib.request.urlopen(f"{base}/api/presets") as resp:
            presets = json.loads(resp.read().decode("utf-8"))
            assert len(presets) == 6

        with urllib.request.urlopen(f"{base}/api/stats?preset=tokyo-shinjuku&grid=3") as resp:
            st = json.loads(resp.read().decode("utf-8"))
            assert st["preset"] == "tokyo-shinjuku"
            assert st["triangle_count"] > 200

        with urllib.request.urlopen(f"{base}/api/export.glb?preset=tokyo-shinjuku&grid=3") as resp:
            glb = resp.read()
            validate_glb(glb)

        with urllib.request.urlopen(f"{base}/api/render?preset=tokyo-shinjuku&grid=3") as resp:
            png = resp.read()
            assert png[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        server.shutdown()
        server.server_close()
