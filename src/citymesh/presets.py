"""Declarative architectural district presets and lighting palettes."""

from __future__ import annotations

from dataclasses import dataclass

RGB = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class MaterialSpec:
    """PBR material definition exported to glTF 2.0 and MTL."""

    name: str
    color: RGB
    metallic: float = 0.05
    roughness: float = 0.78
    emissive: RGB = (0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class TimeOfDayLighting:
    """Sky gradient, directional sunlight, and ambient fill parameters."""

    name: str
    sky_top: RGB
    sky_horizon: RGB
    sun_dir: RGB
    sun_color: RGB
    ambient_color: RGB
    fog_color: RGB
    fog_strength: float
    shadow_alpha: float
    emissive_boost: float


TIME_OF_DAY: dict[str, TimeOfDayLighting] = {
    "day": TimeOfDayLighting(
        name="day",
        sky_top=(0.18, 0.36, 0.62),
        sky_horizon=(0.68, 0.80, 0.92),
        sun_dir=(0.58, 0.76, 0.30),
        sun_color=(1.00, 0.97, 0.90),
        ambient_color=(0.38, 0.44, 0.54),
        fog_color=(0.68, 0.78, 0.88),
        fog_strength=0.14,
        shadow_alpha=0.32,
        emissive_boost=0.18,
    ),
    "golden": TimeOfDayLighting(
        name="golden",
        sky_top=(0.18, 0.22, 0.42),
        sky_horizon=(0.94, 0.62, 0.38),
        sun_dir=(0.76, 0.48, 0.44),
        sun_color=(1.00, 0.78, 0.52),
        ambient_color=(0.34, 0.28, 0.36),
        fog_color=(0.86, 0.60, 0.42),
        fog_strength=0.18,
        shadow_alpha=0.38,
        emissive_boost=0.65,
    ),
    "dusk": TimeOfDayLighting(
        name="dusk",
        sky_top=(0.07, 0.09, 0.20),
        sky_horizon=(0.40, 0.26, 0.44),
        sun_dir=(0.65, 0.45, -0.60),
        sun_color=(0.76, 0.62, 0.86),
        ambient_color=(0.22, 0.24, 0.36),
        fog_color=(0.26, 0.20, 0.34),
        fog_strength=0.20,
        shadow_alpha=0.30,
        emissive_boost=1.00,
    ),
    "night": TimeOfDayLighting(
        name="night",
        sky_top=(0.03, 0.04, 0.10),
        sky_horizon=(0.08, 0.12, 0.22),
        sun_dir=(-0.48, 0.74, 0.48),
        sun_color=(0.38, 0.50, 0.76),
        ambient_color=(0.14, 0.18, 0.28),
        fog_color=(0.07, 0.10, 0.18),
        fog_strength=0.22,
        shadow_alpha=0.26,
        emissive_boost=1.25,
    ),
}


@dataclass(frozen=True, slots=True)
class DistrictPreset:
    """Declarative specification for one architectural district style."""

    id: str
    title: str
    subtitle: str
    style: str
    default_time: str
    default_seed: int
    default_grid: int
    block_size: float
    road_width: float
    avenue_width: float
    min_height: float
    max_height: float
    density: float
    has_canal: bool
    has_central_park: bool
    has_central_plaza: bool
    has_skybridges: bool
    tree_style: str  # "deciduous", "sakura", "palm", "none"
    tree_density: float
    lamp_spacing: float
    camera_azimuth: float
    camera_elevation: float
    palette: dict[str, MaterialSpec]


def _mat(
    name: str,
    color: RGB,
    metallic: float = 0.05,
    roughness: float = 0.80,
    emissive: RGB = (0.0, 0.0, 0.0),
) -> tuple[str, MaterialSpec]:
    return name, MaterialSpec(name, color, metallic, roughness, emissive)


PRESETS: dict[str, DistrictPreset] = {
    "tokyo-shinjuku": DistrictPreset(
        id="tokyo-shinjuku",
        title="Tokyo Shinjuku",
        subtitle="Setback skyscrapers, rooftop penthouses & neon avenues",
        style="setback_skyscraper",
        default_time="dusk",
        default_seed=101,
        default_grid=5,
        block_size=14.0,
        road_width=3.6,
        avenue_width=6.0,
        min_height=9.0,
        max_height=34.0,
        density=0.90,
        has_canal=False,
        has_central_park=False,
        has_central_plaza=False,
        has_skybridges=False,
        tree_style="deciduous",
        tree_density=0.35,
        lamp_spacing=9.0,
        camera_azimuth=38.0,
        camera_elevation=31.0,
        palette=dict([
            _mat("ground", (0.12, 0.13, 0.16), 0.05, 0.90),
            _mat("road", (0.16, 0.17, 0.21), 0.05, 0.82),
            _mat("road_marking", (0.86, 0.86, 0.88), 0.02, 0.70),
            _mat("sidewalk", (0.42, 0.44, 0.48), 0.02, 0.85),
            _mat("plaza", (0.34, 0.36, 0.42), 0.05, 0.80),
            _mat("water", (0.10, 0.26, 0.40), 0.15, 0.15),
            _mat("grass", (0.20, 0.42, 0.24), 0.0, 0.90),
            _mat("bark", (0.28, 0.20, 0.14), 0.0, 0.95),
            _mat("foliage", (0.22, 0.48, 0.26), 0.0, 0.85),
            _mat("wall_a", (0.64, 0.68, 0.74), 0.20, 0.55),
            _mat("wall_b", (0.44, 0.48, 0.56), 0.25, 0.50),
            _mat("wall_c", (0.76, 0.74, 0.70), 0.10, 0.68),
            _mat("roof", (0.26, 0.28, 0.33), 0.20, 0.70),
            _mat("roof_accent", (0.38, 0.42, 0.48), 0.35, 0.45),
            _mat("window_lit", (1.00, 0.86, 0.58), 0.10, 0.20, (0.95, 0.78, 0.42)),
            _mat("window_cool", (0.58, 0.82, 1.00), 0.20, 0.20, (0.45, 0.72, 0.95)),
            _mat("accent_a", (1.00, 0.24, 0.42), 0.10, 0.25, (0.95, 0.18, 0.36)),
            _mat("accent_b", (0.16, 0.88, 0.96), 0.10, 0.25, (0.12, 0.82, 0.92)),
            _mat("lamp_post", (0.22, 0.24, 0.28), 0.70, 0.35),
            _mat("lamp_glow", (1.00, 0.90, 0.70), 0.0, 0.15, (1.00, 0.85, 0.55)),
            _mat("bridge", (0.32, 0.36, 0.42), 0.45, 0.45),
        ]),
    ),
    "kyoto-machiya": DistrictPreset(
        id="kyoto-machiya",
        title="Kyoto Machiya",
        subtitle="Tiled gable townhouses, stone canal & warm lanterns",
        style="machiya_gable",
        default_time="golden",
        default_seed=202,
        default_grid=5,
        block_size=13.0,
        road_width=3.2,
        avenue_width=4.8,
        min_height=3.4,
        max_height=7.8,
        density=0.92,
        has_canal=True,
        has_central_park=False,
        has_central_plaza=False,
        has_skybridges=False,
        tree_style="sakura",
        tree_density=0.65,
        lamp_spacing=7.5,
        camera_azimuth=44.0,
        camera_elevation=32.0,
        palette=dict([
            _mat("ground", (0.26, 0.24, 0.22), 0.0, 0.92),
            _mat("road", (0.36, 0.34, 0.32), 0.02, 0.88),
            _mat("road_marking", (0.58, 0.55, 0.50), 0.0, 0.90),
            _mat("sidewalk", (0.56, 0.52, 0.46), 0.02, 0.86),
            _mat("plaza", (0.60, 0.56, 0.50), 0.02, 0.84),
            _mat("water", (0.14, 0.38, 0.46), 0.15, 0.12),
            _mat("grass", (0.32, 0.46, 0.26), 0.0, 0.92),
            _mat("bark", (0.26, 0.18, 0.13), 0.0, 0.95),
            _mat("foliage", (0.94, 0.66, 0.74), 0.0, 0.82),
            _mat("wall_a", (0.36, 0.24, 0.16), 0.02, 0.85),
            _mat("wall_b", (0.86, 0.82, 0.74), 0.02, 0.84),
            _mat("wall_c", (0.48, 0.34, 0.24), 0.02, 0.85),
            _mat("roof", (0.22, 0.24, 0.28), 0.12, 0.65),
            _mat("roof_accent", (0.32, 0.35, 0.40), 0.15, 0.60),
            _mat("window_lit", (1.00, 0.78, 0.42), 0.0, 0.25, (0.96, 0.68, 0.28)),
            _mat("window_cool", (0.96, 0.86, 0.66), 0.0, 0.30, (0.80, 0.66, 0.38)),
            _mat("accent_a", (0.76, 0.20, 0.16), 0.05, 0.60),
            _mat("accent_b", (0.86, 0.68, 0.36), 0.15, 0.55),
            _mat("lamp_post", (0.20, 0.16, 0.14), 0.15, 0.75),
            _mat("lamp_glow", (1.00, 0.74, 0.36), 0.0, 0.18, (1.00, 0.68, 0.24)),
            _mat("bridge", (0.54, 0.32, 0.20), 0.05, 0.78),
        ]),
    ),
    "manhattan-midtown": DistrictPreset(
        id="manhattan-midtown",
        title="Manhattan Midtown",
        subtitle="Art-Deco spire towers & central green park plaza",
        style="art_deco_spire",
        default_time="day",
        default_seed=303,
        default_grid=5,
        block_size=14.0,
        road_width=3.6,
        avenue_width=5.8,
        min_height=10.0,
        max_height=38.0,
        density=0.88,
        has_canal=False,
        has_central_park=True,
        has_central_plaza=False,
        has_skybridges=False,
        tree_style="deciduous",
        tree_density=0.75,
        lamp_spacing=9.0,
        camera_azimuth=35.0,
        camera_elevation=30.0,
        palette=dict([
            _mat("ground", (0.20, 0.22, 0.24), 0.02, 0.88),
            _mat("road", (0.22, 0.23, 0.26), 0.05, 0.82),
            _mat("road_marking", (0.94, 0.80, 0.28), 0.02, 0.70),
            _mat("sidewalk", (0.64, 0.63, 0.60), 0.02, 0.84),
            _mat("plaza", (0.72, 0.70, 0.66), 0.02, 0.82),
            _mat("water", (0.16, 0.42, 0.58), 0.12, 0.15),
            _mat("grass", (0.26, 0.56, 0.28), 0.0, 0.90),
            _mat("bark", (0.32, 0.22, 0.15), 0.0, 0.95),
            _mat("foliage", (0.24, 0.54, 0.26), 0.0, 0.84),
            _mat("wall_a", (0.78, 0.74, 0.66), 0.08, 0.65),
            _mat("wall_b", (0.52, 0.62, 0.72), 0.45, 0.30),
            _mat("wall_c", (0.66, 0.54, 0.46), 0.06, 0.72),
            _mat("roof", (0.34, 0.38, 0.42), 0.30, 0.55),
            _mat("roof_accent", (0.78, 0.82, 0.86), 0.82, 0.24),
            _mat("window_lit", (0.62, 0.78, 0.92), 0.35, 0.18, (0.22, 0.36, 0.48)),
            _mat("window_cool", (0.48, 0.66, 0.84), 0.45, 0.16, (0.16, 0.28, 0.40)),
            _mat("accent_a", (0.82, 0.70, 0.42), 0.65, 0.32),
            _mat("accent_b", (0.34, 0.58, 0.52), 0.30, 0.48),
            _mat("lamp_post", (0.18, 0.24, 0.22), 0.65, 0.38),
            _mat("lamp_glow", (1.00, 0.94, 0.78), 0.0, 0.20, (0.85, 0.78, 0.55)),
            _mat("bridge", (0.48, 0.50, 0.54), 0.40, 0.45),
        ]),
    ),
    "cyberpunk-neon": DistrictPreset(
        id="cyberpunk-neon",
        title="Cyberpunk Neon",
        subtitle="Rain-slicked megablocks, cyan/magenta signs & skybridges",
        style="cyberpunk_monolith",
        default_time="night",
        default_seed=404,
        default_grid=5,
        block_size=14.0,
        road_width=3.8,
        avenue_width=6.2,
        min_height=12.0,
        max_height=42.0,
        density=0.92,
        has_canal=False,
        has_central_park=False,
        has_central_plaza=False,
        has_skybridges=True,
        tree_style="none",
        tree_density=0.0,
        lamp_spacing=8.5,
        camera_azimuth=48.0,
        camera_elevation=29.0,
        palette=dict([
            _mat("ground", (0.06, 0.07, 0.11), 0.25, 0.32),
            _mat("road", (0.08, 0.10, 0.15), 0.35, 0.22),
            _mat("road_marking", (0.16, 0.88, 0.96), 0.10, 0.25, (0.12, 0.74, 0.85)),
            _mat("sidewalk", (0.18, 0.20, 0.27), 0.20, 0.45),
            _mat("plaza", (0.14, 0.16, 0.22), 0.25, 0.40),
            _mat("water", (0.06, 0.16, 0.26), 0.30, 0.10),
            _mat("grass", (0.12, 0.28, 0.26), 0.0, 0.80),
            _mat("bark", (0.16, 0.14, 0.18), 0.0, 0.90),
            _mat("foliage", (0.14, 0.44, 0.42), 0.0, 0.75),
            _mat("wall_a", (0.18, 0.20, 0.28), 0.38, 0.42),
            _mat("wall_b", (0.13, 0.15, 0.22), 0.45, 0.36),
            _mat("wall_c", (0.24, 0.22, 0.32), 0.30, 0.48),
            _mat("roof", (0.12, 0.14, 0.20), 0.50, 0.40),
            _mat("roof_accent", (0.26, 0.30, 0.40), 0.65, 0.30),
            _mat("window_lit", (0.20, 0.92, 1.00), 0.10, 0.15, (0.15, 0.88, 0.98)),
            _mat("window_cool", (1.00, 0.76, 0.32), 0.10, 0.15, (0.95, 0.68, 0.22)),
            _mat("accent_a", (1.00, 0.14, 0.68), 0.05, 0.15, (1.00, 0.12, 0.66)),
            _mat("accent_b", (0.08, 0.96, 0.88), 0.05, 0.15, (0.08, 0.94, 0.86)),
            _mat("lamp_post", (0.16, 0.18, 0.24), 0.75, 0.30),
            _mat("lamp_glow", (1.00, 0.24, 0.74), 0.0, 0.10, (1.00, 0.20, 0.72)),
            _mat("bridge", (0.24, 0.28, 0.38), 0.55, 0.35),
        ]),
    ),
    "european-oldtown": DistrictPreset(
        id="european-oldtown",
        title="European Old Town",
        subtitle="Terracotta pitched roofs, cobblestone square & clocktower",
        style="european_pitched",
        default_time="day",
        default_seed=505,
        default_grid=5,
        block_size=13.5,
        road_width=3.2,
        avenue_width=5.0,
        min_height=4.8,
        max_height=11.0,
        density=0.90,
        has_canal=False,
        has_central_park=False,
        has_central_plaza=True,
        has_skybridges=False,
        tree_style="deciduous",
        tree_density=0.55,
        lamp_spacing=8.5,
        camera_azimuth=42.0,
        camera_elevation=32.0,
        palette=dict([
            _mat("ground", (0.44, 0.41, 0.37), 0.0, 0.90),
            _mat("road", (0.50, 0.47, 0.43), 0.02, 0.88),
            _mat("road_marking", (0.68, 0.64, 0.58), 0.0, 0.88),
            _mat("sidewalk", (0.70, 0.66, 0.60), 0.02, 0.84),
            _mat("plaza", (0.76, 0.72, 0.64), 0.02, 0.82),
            _mat("water", (0.20, 0.52, 0.64), 0.10, 0.14),
            _mat("grass", (0.30, 0.54, 0.26), 0.0, 0.90),
            _mat("bark", (0.34, 0.24, 0.16), 0.0, 0.94),
            _mat("foliage", (0.26, 0.52, 0.24), 0.0, 0.84),
            _mat("wall_a", (0.90, 0.82, 0.66), 0.02, 0.84),
            _mat("wall_b", (0.86, 0.70, 0.54), 0.02, 0.84),
            _mat("wall_c", (0.88, 0.86, 0.80), 0.02, 0.84),
            _mat("roof", (0.72, 0.30, 0.20), 0.04, 0.78),
            _mat("roof_accent", (0.26, 0.38, 0.36), 0.25, 0.52),
            _mat("window_lit", (0.98, 0.86, 0.60), 0.05, 0.24, (0.65, 0.52, 0.28)),
            _mat("window_cool", (0.34, 0.44, 0.54), 0.18, 0.28),
            _mat("accent_a", (0.84, 0.74, 0.44), 0.45, 0.38),
            _mat("accent_b", (0.58, 0.26, 0.20), 0.05, 0.75),
            _mat("lamp_post", (0.18, 0.20, 0.22), 0.65, 0.40),
            _mat("lamp_glow", (1.00, 0.90, 0.66), 0.0, 0.18, (0.92, 0.80, 0.46)),
            _mat("bridge", (0.66, 0.60, 0.52), 0.04, 0.84),
        ]),
    ),
    "desert-oasis": DistrictPreset(
        id="desert-oasis",
        title="Desert Oasis Citadel",
        subtitle="Terraced sandstone courtyards, domes & palm clusters",
        style="desert_terraced",
        default_time="golden",
        default_seed=606,
        default_grid=5,
        block_size=13.5,
        road_width=3.2,
        avenue_width=4.8,
        min_height=4.0,
        max_height=13.0,
        density=0.84,
        has_canal=False,
        has_central_park=False,
        has_central_plaza=True,
        has_skybridges=False,
        tree_style="palm",
        tree_density=0.75,
        lamp_spacing=9.5,
        camera_azimuth=36.0,
        camera_elevation=31.0,
        palette=dict([
            _mat("ground", (0.80, 0.66, 0.46), 0.0, 0.94),
            _mat("road", (0.72, 0.58, 0.40), 0.0, 0.92),
            _mat("road_marking", (0.84, 0.72, 0.54), 0.0, 0.92),
            _mat("sidewalk", (0.84, 0.72, 0.54), 0.0, 0.90),
            _mat("plaza", (0.86, 0.75, 0.58), 0.0, 0.88),
            _mat("water", (0.14, 0.58, 0.66), 0.10, 0.12),
            _mat("grass", (0.38, 0.54, 0.26), 0.0, 0.90),
            _mat("bark", (0.48, 0.34, 0.20), 0.0, 0.95),
            _mat("foliage", (0.30, 0.56, 0.24), 0.0, 0.82),
            _mat("wall_a", (0.88, 0.73, 0.52), 0.0, 0.90),
            _mat("wall_b", (0.82, 0.62, 0.42), 0.0, 0.90),
            _mat("wall_c", (0.92, 0.82, 0.64), 0.0, 0.88),
            _mat("roof", (0.76, 0.58, 0.38), 0.0, 0.90),
            _mat("roof_accent", (0.88, 0.70, 0.34), 0.35, 0.42),
            _mat("window_lit", (1.00, 0.80, 0.44), 0.0, 0.24, (0.92, 0.68, 0.30)),
            _mat("window_cool", (0.28, 0.22, 0.18), 0.0, 0.85),
            _mat("accent_a", (0.16, 0.52, 0.62), 0.10, 0.45),
            _mat("accent_b", (0.76, 0.36, 0.22), 0.05, 0.78),
            _mat("lamp_post", (0.36, 0.26, 0.18), 0.35, 0.65),
            _mat("lamp_glow", (1.00, 0.80, 0.42), 0.0, 0.18, (1.00, 0.74, 0.30)),
            _mat("bridge", (0.78, 0.64, 0.46), 0.0, 0.90),
        ]),
    ),
}


def list_presets() -> list[DistrictPreset]:
    """Return all built-in architectural district presets in display order."""
    return list(PRESETS.values())


def get_preset(name: str) -> DistrictPreset:
    """Look up a district preset by id (case-insensitive)."""
    key = name.strip().lower()
    if key not in PRESETS:
        valid = ", ".join(PRESETS)
        raise ValueError(f"Unknown preset {name!r}. Choose from: {valid}")
    return PRESETS[key]


def get_lighting(time_of_day: str) -> TimeOfDayLighting:
    """Look up a time-of-day lighting preset."""
    key = time_of_day.strip().lower()
    if key not in TIME_OF_DAY:
        valid = ", ".join(TIME_OF_DAY)
        raise ValueError(f"Unknown time_of_day {time_of_day!r}. Choose from: {valid}")
    return TIME_OF_DAY[key]
