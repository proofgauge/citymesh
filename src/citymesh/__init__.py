"""citymesh: Commercial-use procedural 3D city & district mesh generator."""

from .exporter import export_glb, export_obj_mtl, validate_glb
from .generator import CityMesh, CityParams, generate_city
from .presets import PRESETS, DistrictPreset, get_preset, list_presets
from .renderer import render_city, render_demo_gif, render_proof_sheet

__all__ = [
    "CityMesh",
    "CityParams",
    "DistrictPreset",
    "PRESETS",
    "export_glb",
    "export_obj_mtl",
    "generate_city",
    "get_preset",
    "list_presets",
    "render_city",
    "render_demo_gif",
    "render_proof_sheet",
    "validate_glb",
]
__version__ = "1.0.0"
