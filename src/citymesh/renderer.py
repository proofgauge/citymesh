"""Fast CPU perspective 3D preview renderer, proof-sheet composer, and turntable GIF maker."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .exporter import _commit
from .generator import DECAL_MATERIALS, GROUND_MATERIALS, CityMesh, CityParams, generate_city
from .presets import get_lighting, list_presets
from .raster import _MAX_SCREEN_COORD, rasterize_pixel_depth, validate_structure_depth_request


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _sky_gradient(width: int, height: int, top: tuple[float, float, float], horizon: tuple[float, float, float]) -> Image.Image:
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    # Curve so horizon glow sits around the lower 60% of sky
    t = np.clip(t * 1.15, 0.0, 1.0) ** 0.85
    c_top = np.asarray(top, dtype=np.float32)[None, None, :]
    c_hor = np.asarray(horizon, dtype=np.float32)[None, None, :]
    grad = np.clip((c_top * (1.0 - t) + c_hor * t) * 255.0, 0, 255).astype(np.uint8)
    rgb = np.broadcast_to(grad, (height, width, 3)).copy()
    return Image.fromarray(rgb, mode="RGB")


def render_city(
    city: CityMesh,
    *,
    width: int = 960,
    height: int = 600,
    azimuth: float | None = None,
    elevation: float | None = None,
    hud: bool = True,
    supersample: int = 2,
    structure_pixel_depth: bool = False,
) -> Image.Image:
    """Render a CPU preview; optionally depth-test only the 3D structure layer."""
    if type(structure_pixel_depth) is not bool:
        raise ValueError("structure_pixel_depth must be a bool")
    if structure_pixel_depth:
        validate_structure_depth_request(city, width, height, supersample, azimuth, elevation)
        width, height = int(width), int(height)
    if (type(width) is not int or type(height) is not int or min(width, height) < 1
            or width * height > 7680 * 4320):
        raise ValueError("Choose positive integer dimensions up to 8K total pixels")
    ss = max(1, min(2, int(supersample)))
    rw, rh = width * ss, height * ss
    lighting = get_lighting(city.time_of_day)

    az_deg = city.preset.camera_azimuth if azimuth is None else float(azimuth)
    el_deg = city.preset.camera_elevation if elevation is None else float(elevation)
    if not math.isfinite(az_deg) or not math.isfinite(el_deg):
        raise ValueError("Camera angles must be finite")
    az = math.radians(az_deg)
    el = math.radians(max(12.0, min(75.0, el_deg)))

    # Scene bounds & camera orbit distance
    bmin = np.asarray(city.stats.bounds_min, dtype=np.float32)
    bmax = np.asarray(city.stats.bounds_max, dtype=np.float32)
    center = np.array([(bmin[0] + bmax[0]) * 0.5, max(2.0, bmax[1] * 0.24), (bmin[2] + bmax[2]) * 0.5], dtype=np.float32)
    span_xz = float(max(bmax[0] - bmin[0], bmax[2] - bmin[2]))
    cam_dist = span_xz * 1.24 + float(bmax[1]) * 0.48

    cam_pos = center + np.array(
        [
            cam_dist * math.cos(el) * math.sin(az),
            cam_dist * math.sin(el),
            cam_dist * math.cos(el) * math.cos(az),
        ],
        dtype=np.float32,
    )

    fwd = center - cam_pos
    fwd_len = np.linalg.norm(fwd)
    if structure_pixel_depth and (not np.isfinite(fwd_len) or fwd_len <= 1e-6):
        raise ValueError("structure_pixel_depth camera direction is degenerate")
    fwd /= fwd_len
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    right_len = np.linalg.norm(right)
    if structure_pixel_depth and (not np.isfinite(right_len) or right_len <= 1e-6):
        raise ValueError("structure_pixel_depth camera right axis is degenerate")
    right /= right_len
    up = np.cross(right, fwd)

    focal = rw * 0.92
    cx_img = rw * 0.5
    cy_img = rh * 0.44

    sun_dir = np.asarray(lighting.sun_dir, dtype=np.float32)
    sun_dir = sun_dir / np.linalg.norm(sun_dir)
    sun_col = np.asarray(lighting.sun_color, dtype=np.float32)
    amb_col = np.asarray(lighting.ambient_color, dtype=np.float32)
    fog_col = np.asarray(lighting.fog_color, dtype=np.float32)

    img = _sky_gradient(rw, rh, lighting.sky_top, lighting.sky_horizon)
    draw = ImageDraw.Draw(img, "RGBA")

    def project_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = pts - cam_pos
        vx = rel @ right
        vy = rel @ up
        vz = rel @ fwd
        safe_z = np.maximum(vz, 0.25)
        sx = cx_img + (vx / safe_z) * focal
        sy = cy_img - (vy / safe_z) * focal
        return sx, sy, vz

    def render_layer(mat_names: list[str], apply_decal_bias: bool) -> None:
        nonlocal img
        all_tri_xy: list[np.ndarray] = []
        all_tri_z: list[np.ndarray] = []
        all_tri_rgb: list[np.ndarray] = []
        all_vertex_z: list[np.ndarray] = []
        depth_structures = structure_pixel_depth and apply_decal_bias

        max_y = max(1.0, float(bmax[1]))

        for mat_name in mat_names:
            bucket = city.primitives.get(mat_name)
            if bucket is None or bucket.triangle_count == 0:
                continue
            spec = city.materials[mat_name]
            pos = bucket.positions
            nrm = bucket.normals
            idx = bucket.indices

            v0 = pos[idx[:, 0]]
            v1 = pos[idx[:, 1]]
            v2 = pos[idx[:, 2]]
            tri_n = nrm[idx[:, 0]]
            tri_c = (v0 + v1 + v2) / 3.0

            # Backface culling in world space
            to_cam = cam_pos - tri_c
            facing = np.sum(tri_n * to_cam, axis=1) > 0.0
            if not np.any(facing):
                continue

            v0, v1, v2 = v0[facing], v1[facing], v2[facing]
            tri_n = tri_n[facing]
            tri_c = tri_c[facing]

            sx0, sy0, z0 = project_points(v0)
            sx1, sy1, z1 = project_points(v1)
            sx2, sy2, z2 = project_points(v2)

            in_front = (z0 > 0.5) & (z1 > 0.5) & (z2 > 0.5)
            if not np.any(in_front):
                continue

            sx0, sy0, z0 = sx0[in_front], sy0[in_front], z0[in_front]
            sx1, sy1, z1 = sx1[in_front], sy1[in_front], z1[in_front]
            sx2, sy2, z2 = sx2[in_front], sy2[in_front], z2[in_front]
            tri_n = tri_n[in_front]
            tri_c = tri_c[in_front]

            depth = (z0 + z1 + z2) / 3.0
            if apply_decal_bias and mat_name in DECAL_MATERIALS:
                depth = depth - 0.16

            # Directional sunlight + hemisphere ambient + height AO + emissive + fog
            ndotl = np.maximum(0.0, tri_n @ sun_dir)[:, None]
            hemi = (0.55 + 0.45 * np.clip(tri_n[:, 1], -1.0, 1.0))[:, None]
            ao = (0.76 + 0.24 * np.clip(tri_c[:, 1] / max_y, 0.0, 1.0))[:, None]

            base = np.asarray(spec.color, dtype=np.float32)[None, :]
            emissive = np.asarray(spec.emissive, dtype=np.float32)[None, :] * lighting.emissive_boost

            lit = base * (amb_col[None, :] * hemi + sun_col[None, :] * ndotl * 0.92) * ao + emissive

            # Subtle aerial perspective fog
            fog_t = np.clip((depth - cam_dist * 0.72) / (span_xz * 1.45), 0.0, 1.0)[:, None] * lighting.fog_strength
            shaded = lit * (1.0 - fog_t) + fog_col[None, :] * fog_t
            rgb = np.clip(shaded * 255.0, 0, 255).astype(np.uint8)

            xy = np.stack([sx0, sy0, sx1, sy1, sx2, sy2], axis=1)
            if structure_pixel_depth and (not np.isfinite(xy).all()
                                          or np.any(np.abs(xy) > _MAX_SCREEN_COORD)):
                raise ValueError("structure_pixel_depth projected coordinates exceed the bounded preview")
            all_tri_xy.append(xy)
            all_tri_z.append(depth)
            all_tri_rgb.append(rgb)
            if depth_structures:
                # True physical camera Z. Keep the legacy biased mean depth
                # above for unchanged fog/color and exact-tie draw ordering.
                all_vertex_z.append(np.stack([z0, z1, z2], axis=1))

        if not all_tri_xy:
            return

        xy_cat = np.concatenate(all_tri_xy, axis=0)
        z_cat = np.concatenate(all_tri_z, axis=0)
        rgb_cat = np.concatenate(all_tri_rgb, axis=0)

        if depth_structures:
            img = rasterize_pixel_depth(img, xy_cat.reshape(-1, 3, 2),
                                        np.concatenate(all_vertex_z, axis=0), z_cat, rgb_cat)
            return

        order = np.argsort(-z_cat, kind="mergesort")
        xy_sorted = xy_cat[order].tolist()
        rgb_sorted = rgb_cat[order].tolist()

        poly = draw.polygon
        for coords, col in zip(xy_sorted, rgb_sorted, strict=True):
            poly(coords, fill=(col[0], col[1], col[2], 255))

    # 1. Ground deck (base, roads, markings, sidewalks, plazas, water, grass)
    ground_order = [
        m
        for m in ("ground", "road", "road_marking", "sidewalk", "plaza", "grass", "water")
        if m in city.primitives
    ]
    render_layer(ground_order, apply_decal_bias=False)

    # 2. Directional ground cast shadows from building footprints
    if city.shadows and sun_dir[1] > 0.15:
        sx_step = -sun_dir[0] / sun_dir[1]
        sz_step = -sun_dir[2] / sun_dir[1]
        alpha = int(lighting.shadow_alpha * 255)
        sh_col = (10, 12, 22, alpha)
        for sf in city.shadows:
            if structure_pixel_depth:
                cx, cz, w, d, h = map(float, (sf.cx, sf.cz, sf.w, sf.d, sf.h))
            else:
                cx, cz, w, d, h = sf.cx, sf.cz, sf.w, sf.d, sf.h
            sh_dx = max(-22.0, min(22.0, sx_step * h * 0.72))
            sh_dz = max(-22.0, min(22.0, sz_step * h * 0.72))
            x0, x1 = cx - w * 0.5, cx + w * 0.5
            z0, z1 = cz - d * 0.5, cz + d * 0.5
            # Projected shadow quad along sun direction
            pts = np.array(
                [
                    [x0, 0.31, z0],
                    [x1, 0.31, z0],
                    [x1, 0.31, z1],
                    [x0, 0.31, z1],
                    [x0 + sh_dx, 0.31, z0 + sh_dz],
                    [x1 + sh_dx, 0.31, z0 + sh_dz],
                    [x1 + sh_dx, 0.31, z1 + sh_dz],
                    [x0 + sh_dx, 0.31, z1 + sh_dz],
                ],
                dtype=np.float32,
            )
            px, py, pz = project_points(pts)
            if np.all(pz > 0.5):
                if structure_pixel_depth and (not np.isfinite(px).all() or not np.isfinite(py).all()
                                             or np.any(np.abs(px) > _MAX_SCREEN_COORD)
                                             or np.any(np.abs(py) > _MAX_SCREEN_COORD)):
                    raise ValueError("structure_pixel_depth shadow coordinates exceed the bounded preview")
                # Draw convex shadow hull using shifted footprint + connecting quads
                draw.polygon([(px[4], py[4]), (px[5], py[5]), (px[6], py[6]), (px[7], py[7])], fill=sh_col)
                draw.polygon([(px[0], py[0]), (px[1], py[1]), (px[5], py[5]), (px[4], py[4])], fill=sh_col)
                draw.polygon([(px[1], py[1]), (px[2], py[2]), (px[6], py[6]), (px[5], py[5])], fill=sh_col)
                draw.polygon([(px[2], py[2]), (px[3], py[3]), (px[7], py[7]), (px[6], py[6])], fill=sh_col)
                draw.polygon([(px[3], py[3]), (px[0], py[0]), (px[4], py[4]), (px[7], py[7])], fill=sh_col)

    # 3. 3D Structures (buildings, roofs, windows, neon, trees, lamps, bridges)
    struct_mats = [m for m in city.primitives if m not in GROUND_MATERIALS]
    render_layer(struct_mats, apply_decal_bias=True)

    if ss > 1:
        img = img.resize((width, height), Image.Resampling.LANCZOS)

    if hud:
        _draw_hud(img, city)

    return img


def _draw_hud(img: Image.Image, city: CityMesh) -> None:
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    bar_h = max(46, int(h * 0.105))
    od.rectangle([(0, h - bar_h), (w, h)], fill=(10, 13, 20, 212))
    od.line([(0, h - bar_h), (w, h - bar_h)], fill=(65, 82, 110, 180), width=1)

    font_title = _load_font(max(13, int(bar_h * 0.34)), bold=True)
    font_sub = _load_font(max(10, int(bar_h * 0.24)), bold=False)
    font_stat = _load_font(max(11, int(bar_h * 0.26)), bold=True)

    pad_x = max(12, int(w * 0.02))
    y_top = h - bar_h + int(bar_h * 0.14)
    y_bot = h - bar_h + int(bar_h * 0.56)

    od.text((pad_x, y_top), city.preset.title, fill=(242, 246, 252, 255), font=font_title)
    od.text((pad_x, y_bot), city.preset.subtitle, fill=(162, 176, 198, 255), font=font_sub)

    s = city.stats
    stat_line_1 = f"VERTS {s.vertex_count:,}   TRIS {s.triangle_count:,}   BLDGS {s.building_count}"
    stat_line_2 = f"SEED {s.seed}   GRID {s.grid_size}x{s.grid_size}   {city.time_of_day.upper()}   MIT · GLB+OBJ"

    bb1 = od.textbbox((0, 0), stat_line_1, font=font_stat)
    bb2 = od.textbbox((0, 0), stat_line_2, font=font_sub)
    od.text((w - pad_x - (bb1[2] - bb1[0]), y_top + 1), stat_line_1, fill=(116, 216, 255, 255), font=font_stat)
    od.text((w - pad_x - (bb2[2] - bb2[0]), y_bot), stat_line_2, fill=(182, 196, 214, 255), font=font_sub)

    img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"))


def _preview_path(path: str | Path, ext: str, overwrite: bool) -> Path:
    out = Path(path)
    if out.suffix.lower() != ext or out.is_symlink() or (out.exists() and not out.is_file()):
        raise ValueError(f"Expected a regular {ext} file")
    if not overwrite and out.exists():
        raise FileExistsError(f"{out} already exists. Use --force to replace it.")
    return out


def _save_preview(out: Path, img: Image.Image, overwrite: bool, **options) -> Path:
    encoded = io.BytesIO()
    img.save(encoded, format=out.suffix[1:].upper(), **options)
    _commit({out: encoded.getvalue()}, overwrite)
    return out


def render_proof_sheet(
    output_path: str | Path,
    *,
    tile_width: int = 620,
    tile_height: int = 410,
    overwrite: bool = True,
) -> Path:
    """Render a 3x2 comparison proof sheet covering all 6 architectural district presets."""
    out = _preview_path(output_path, ".png", overwrite)
    if (type(tile_width) is not int or type(tile_height) is not int or min(tile_width, tile_height) < 1
            or tile_width * tile_height > 7680 * 4320):
        raise ValueError("Choose positive integer tile dimensions up to 8K total pixels")
    presets = list_presets()
    cols, rows = 3, 2
    gap = 18
    header_h = 74
    sheet_w = cols * tile_width + (cols + 1) * gap
    sheet_h = header_h + rows * tile_height + (rows + 1) * gap

    canvas = Image.new("RGB", (sheet_w, sheet_h), (12, 15, 22))
    draw = ImageDraw.Draw(canvas)

    font_h1 = _load_font(26, bold=True)
    font_h2 = _load_font(14, bold=False)
    draw.text((gap, 14), "citymesh v1.0.0 — Procedural 3D City & District Generator", fill=(244, 248, 255), font=font_h1)
    draw.text(
        (gap, 46),
        "MIT-licensed commercial-use 3D urban geometry · Binary glTF 2.0 (.glb) & Wavefront (.obj + .mtl) · 6 architectural presets",
        fill=(156, 174, 200),
        font=font_h2,
    )

    for idx, preset in enumerate(presets):
        r, c = divmod(idx, cols)
        city = generate_city(CityParams(preset=preset.id))
        tile = render_city(city, width=tile_width, height=tile_height, hud=True, supersample=2)
        x = gap + c * (tile_width + gap)
        y = header_h + gap + r * (tile_height + gap)
        canvas.paste(tile, (x, y))
        draw.rectangle([(x, y), (x + tile_width - 1, y + tile_height - 1)], outline=(52, 66, 90), width=1)

    return _save_preview(out, canvas, overwrite, optimize=True)


def render_demo_gif(
    output_path: str | Path,
    *,
    width: int = 480,
    height: int = 270,
    fps: int = 10,
    frames_per_preset: int = 12,
    overwrite: bool = True,
    preset_ids: tuple[str, ...] = (
        "tokyo-shinjuku",
        "kyoto-machiya",
        "cyberpunk-neon",
        "european-oldtown",
    ),
) -> Path:
    """Render a smooth 3D turntable GIF cycling across featured districts."""
    out = _preview_path(output_path, ".gif", overwrite)
    if not preset_ids or type(frames_per_preset) is not int or frames_per_preset < 1:
        raise ValueError("The demo requires a preset and at least one frame")
    if type(fps) is not int or not 1 <= fps <= 100:
        raise ValueError("Choose an integer frame rate from 1 to 100")
    frames: list[Image.Image] = []
    for pid in preset_ids:
        city = generate_city(CityParams(preset=pid))
        base_az = city.preset.camera_azimuth
        for f in range(frames_per_preset):
            az = base_az + (360.0 / frames_per_preset) * f
            frame = render_city(
                city,
                width=width,
                height=height,
                azimuth=az,
                elevation=city.preset.camera_elevation,
                hud=True,
                supersample=1,
            )
            frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=192))

    ticks = [(100 * i + fps // 2) // fps for i in range(len(frames) + 1)]
    delays = [10 * (b - a) for a, b in zip(ticks[:-1], ticks[1:], strict=True)]
    return _save_preview(out, frames[0], overwrite, save_all=True, append_images=frames[1:],
                         duration=delays, loop=0, optimize=True)
