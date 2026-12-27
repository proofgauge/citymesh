"""Command-line interface for citymesh."""

from __future__ import annotations

import argparse
import sys

from .exporter import export_city
from .generator import CityParams, generate_city
from .presets import list_presets
from .renderer import _preview_path, _save_preview, render_city, render_demo_gif, render_proof_sheet
from .studio import run_studio


def _add_city_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preset", default="tokyo-shinjuku", help="Architectural district preset id")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic RNG seed")
    parser.add_argument("--grid", type=int, default=None, help="City grid size (blocks per side, 2-10)")
    parser.add_argument("--density", type=float, default=None, help="Building parcel density (0.2-1.0)")
    parser.add_argument("--height-scale", type=float, default=1.0, help="Building height multiplier")
    parser.add_argument("--time-of-day", default=None, choices=["day", "golden", "dusk", "night"], help="Lighting mood")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="citymesh",
        description="Commercial-use procedural 3D city & district mesh generator (.glb / .obj + CPU preview).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all 6 built-in architectural district presets")

    p_exp = sub.add_parser("export", help="Generate and export a 3D city mesh (.glb, .obj, or both)")
    _add_city_args(p_exp)
    p_exp.add_argument("--format", dest="fmt", choices=["glb", "obj", "both"], help="Defaults to the extension, or GLB for a plain stem")
    p_exp.add_argument("--force", action="store_true", help="Replace all selected mesh files")
    p_exp.add_argument("-o", "--output", required=True, help="Output file path (e.g. city.glb or city.obj)")

    p_ren = sub.add_parser("render", help="Render a 3D perspective PNG preview of a generated city")
    _add_city_args(p_ren)
    p_ren.add_argument("--width", type=int, default=960, help="Output width in pixels")
    p_ren.add_argument("--height", type=int, default=600, help="Output height in pixels")
    p_ren.add_argument("--azimuth", type=float, default=None, help="Camera azimuth angle in degrees")
    p_ren.add_argument("--elevation", type=float, default=None, help="Camera elevation angle in degrees")
    p_ren.add_argument("--supersample", type=int, choices=(1, 2), default=2,
                       help="Raster scale (default 2, use 1 to match Studio)")
    p_ren.add_argument("--no-hud", action="store_true", help="Disable bottom HUD bar")
    p_ren.add_argument("-o", "--output", required=True, help="Output PNG path")

    p_sheet = sub.add_parser("sheet", help="Render the 3x2 comparison proof sheet for all 6 presets")
    p_sheet.add_argument("-o", "--output", default="docs/proof-sheet.png", help="Output PNG path")

    p_demo = sub.add_parser("demo", help="Render the 3D turntable demo GIF")
    p_demo.add_argument("-o", "--output", default="docs/demo.gif", help="Output GIF path")
    p_demo.add_argument("--width", type=int, default=480, help="GIF width")
    p_demo.add_argument("--height", type=int, default=270, help="GIF height")
    p_demo.add_argument("--fps", type=int, default=10, help="Frames per second")
    p_demo.add_argument("--no-hud", action="store_true", help="Disable bottom HUD bar")

    for preview in (p_ren, p_sheet, p_demo):
        preview.add_argument("--fit", action="store_true", help="Keep the complete mesh in view at all azimuths")
        preview.add_argument("--force", action="store_true", help="Replace the selected preview")

    p_studio = sub.add_parser("studio", help="Launch the local dark-mode web studio")
    p_studio.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_studio.add_argument("--port", type=int, default=8765, help="Bind port")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        return _run(args)
    except (OSError, ValueError, OverflowError) as exc:
        print(f"citymesh error: {exc}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    if args.command == "list":
        for p in list_presets():
            print(f"{p.id:<18} {p.title:<22} ({p.default_time}) — {p.subtitle}")
        return 0

    if args.command == "export":
        city = generate_city(
            CityParams(
                preset=args.preset,
                seed=args.seed,
                grid_size=args.grid,
                density=args.density,
                height_scale=args.height_scale,
                time_of_day=args.time_of_day,
            )
        )
        outputs = export_city(city, args.output, fmt=args.fmt, overwrite=args.force)
        for path in outputs:
            print(f"Exported {path.suffix[1:].upper()} -> {path} ({path.stat().st_size:,} bytes)")
        print(f"{city.stats.vertex_count:,} verts, {city.stats.triangle_count:,} tris, "
              f"{city.stats.building_count} buildings")
        return 0

    if args.command == "render":
        out = _preview_path(args.output, ".png", args.force)
        city = generate_city(
            CityParams(
                preset=args.preset,
                seed=args.seed,
                grid_size=args.grid,
                density=args.density,
                height_scale=args.height_scale,
                time_of_day=args.time_of_day,
            )
        )
        img = render_city(
            city,
            width=args.width,
            height=args.height,
            azimuth=args.azimuth,
            elevation=args.elevation,
            hud=not args.no_hud,
            supersample=args.supersample,
            fit=args.fit,
        )
        _save_preview(out, img, args.force)
        print(f"Rendered preview -> {out} ({img.size[0]}x{img.size[1]})")
        return 0

    if args.command == "sheet":
        out = render_proof_sheet(args.output, overwrite=args.force, fit=args.fit)
        print(f"Rendered proof sheet -> {out}")
        return 0

    if args.command == "demo":
        out = render_demo_gif(args.output, width=args.width, height=args.height, fps=args.fps,
                              overwrite=args.force, fit=args.fit, hud=not args.no_hud)
        print(f"Rendered demo GIF -> {out} ({out.stat().st_size:,} bytes)")
        return 0

    if args.command == "studio":
        run_studio(host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
