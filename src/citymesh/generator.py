"""Pure-Python + NumPy procedural 3D city and district mesh generator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .presets import TIME_OF_DAY, DistrictPreset, MaterialSpec, get_preset

GROUND_MATERIALS = frozenset(
    {"ground", "road", "road_marking", "sidewalk", "plaza", "water", "grass"}
)
DECAL_MATERIALS = frozenset({"window_lit", "window_cool", "accent_a", "accent_b"})


@dataclass(frozen=True, slots=True)
class CityParams:
    """User-configurable parameters for procedural city generation."""

    preset: str = "tokyo-shinjuku"
    seed: int | None = None
    grid_size: int | None = None
    density: float | None = None
    height_scale: float = 1.0
    time_of_day: str | None = None


@dataclass(slots=True)
class MeshBucket:
    """Indexed triangle mesh for a single material."""

    positions: np.ndarray  # (N, 3) float32
    normals: np.ndarray  # (N, 3) float32
    indices: np.ndarray  # (M, 3) uint32

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0])


@dataclass(frozen=True, slots=True)
class ShadowFootprint:
    """Building footprint used for crisp directional ground cast shadows."""

    cx: float
    cz: float
    w: float
    d: float
    h: float


@dataclass(frozen=True, slots=True)
class CityStats:
    """Summary geometry statistics for a generated city."""

    preset: str
    seed: int
    grid_size: int
    vertex_count: int
    triangle_count: int
    building_count: int
    tree_count: int
    lamp_count: int
    block_count: int
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]


@dataclass(slots=True)
class CityMesh:
    """Complete procedural 3D city mesh with PBR materials and metadata."""

    preset: DistrictPreset
    params: CityParams
    time_of_day: str
    materials: dict[str, MaterialSpec]
    primitives: dict[str, MeshBucket]
    shadows: list[ShadowFootprint]
    stats: CityStats


@dataclass(slots=True)
class _MeshBuilder:
    """Mutable triangle accumulator with guaranteed outward CCW normals."""

    _pos: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    _nrm: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    shadows: list[ShadowFootprint] = field(default_factory=list)
    building_count: int = 0
    tree_count: int = 0
    lamp_count: int = 0
    block_count: int = 0

    def add_tri(
        self,
        mat: str,
        v0: tuple[float, float, float],
        v1: tuple[float, float, float],
        v2: tuple[float, float, float],
    ) -> None:
        ux, uy, uz = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        vx, vy, vz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        length = math.sqrt(nx * nx + ny * ny + nz * nz)
        if length < 1e-9:
            return
        n = (nx / length, ny / length, nz / length)
        pos_list = self._pos.setdefault(mat, [])
        nrm_list = self._nrm.setdefault(mat, [])
        pos_list.extend((v0, v1, v2))
        nrm_list.extend((n, n, n))

    def add_tri_outward(
        self,
        mat: str,
        v0: tuple[float, float, float],
        v1: tuple[float, float, float],
        v2: tuple[float, float, float],
        center: tuple[float, float, float],
    ) -> None:
        ux, uy, uz = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        vx, vy, vz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        cx = (v0[0] + v1[0] + v2[0]) / 3.0 - center[0]
        cy = (v0[1] + v1[1] + v2[1]) / 3.0 - center[1]
        cz = (v0[2] + v1[2] + v2[2]) / 3.0 - center[2]
        if nx * cx + ny * cy + nz * cz < 0.0:
            self.add_tri(mat, v0, v2, v1)
        else:
            self.add_tri(mat, v0, v1, v2)

    def add_quad(
        self,
        mat: str,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        c: tuple[float, float, float],
        d: tuple[float, float, float],
    ) -> None:
        self.add_tri(mat, a, b, c)
        self.add_tri(mat, a, c, d)

    def add_box(
        self,
        cx: float,
        cz: float,
        y0: float,
        w: float,
        d: float,
        h: float,
        mat: str,
        *,
        top_mat: str | None = None,
        include_bottom: bool = False,
        max_seg_h: float = 5.5,
    ) -> None:
        if w <= 0.0 or d <= 0.0 or h <= 0.0:
            return
        x0, x1 = cx - w * 0.5, cx + w * 0.5
        z0, z1 = cz - d * 0.5, cz + d * 0.5
        y1 = y0 + h

        # Top face (+Y)
        self.add_quad(
            top_mat or mat,
            (x0, y1, z1),
            (x1, y1, z1),
            (x1, y1, z0),
            (x0, y1, z0),
        )
        if include_bottom:
            self.add_quad(
                mat,
                (x0, y0, z0),
                (x1, y0, z0),
                (x1, y0, z1),
                (x0, y0, z1),
            )

        # Subdivide tall walls vertically for crisp depth sorting & clean topology
        segs = max(1, int(math.ceil(h / max_seg_h))) if max_seg_h > 0 else 1
        dy = h / segs
        for s in range(segs):
            sy0 = y0 + s * dy
            sy1 = sy0 + dy
            # Front (+Z)
            self.add_quad(mat, (x0, sy0, z1), (x1, sy0, z1), (x1, sy1, z1), (x0, sy1, z1))
            # Back (-Z)
            self.add_quad(mat, (x1, sy0, z0), (x0, sy0, z0), (x0, sy1, z0), (x1, sy1, z0))
            # Right (+X)
            self.add_quad(mat, (x1, sy0, z1), (x1, sy0, z0), (x1, sy1, z0), (x1, sy1, z1))
            # Left (-X)
            self.add_quad(mat, (x0, sy0, z0), (x0, sy0, z1), (x0, sy1, z1), (x0, sy1, z0))

    def add_gable_roof(
        self,
        cx: float,
        cz: float,
        y0: float,
        w: float,
        d: float,
        h: float,
        mat: str,
        wall_mat: str,
        *,
        ridge_x: bool = True,
        overhang: float = 0.35,
    ) -> None:
        ew = w + overhang * 2.0
        ed = d + overhang * 2.0
        x0, x1 = cx - ew * 0.5, cx + ew * 0.5
        z0, z1 = cz - ed * 0.5, cz + ed * 0.5
        y1 = y0 + h
        center = (cx, y0 + h * 0.25, cz)

        if ridge_x:
            r0 = (x0, y1, cz)
            r1 = (x1, y1, cz)
            # Two roof slopes
            self.add_tri_outward(mat, (x0, y0, z1), (x1, y0, z1), r1, center)
            self.add_tri_outward(mat, (x0, y0, z1), r1, r0, center)
            self.add_tri_outward(mat, (x1, y0, z0), (x0, y0, z0), r0, center)
            self.add_tri_outward(mat, (x1, y0, z0), r0, r1, center)
            # Two gable end triangles
            self.add_tri_outward(wall_mat, (x0, y0, z0), (x0, y0, z1), r0, center)
            self.add_tri_outward(wall_mat, (x1, y0, z1), (x1, y0, z0), r1, center)
        else:
            r0 = (cx, y1, z0)
            r1 = (cx, y1, z1)
            self.add_tri_outward(mat, (x1, y0, z1), (x1, y0, z0), r0, center)
            self.add_tri_outward(mat, (x1, y0, z1), r0, r1, center)
            self.add_tri_outward(mat, (x0, y0, z0), (x0, y0, z1), r1, center)
            self.add_tri_outward(mat, (x0, y0, z0), r1, r0, center)
            self.add_tri_outward(wall_mat, (x0, y0, z1), (x1, y0, z1), r1, center)
            self.add_tri_outward(wall_mat, (x1, y0, z0), (x0, y0, z0), r0, center)

    def add_hip_roof(
        self,
        cx: float,
        cz: float,
        y0: float,
        w: float,
        d: float,
        h: float,
        mat: str,
        *,
        overhang: float = 0.28,
    ) -> None:
        ew = w + overhang * 2.0
        ed = d + overhang * 2.0
        x0, x1 = cx - ew * 0.5, cx + ew * 0.5
        z0, z1 = cz - ed * 0.5, cz + ed * 0.5
        y1 = y0 + h
        center = (cx, y0 + h * 0.2, cz)

        if ew >= ed:
            inset = min(ed * 0.42, ew * 0.35)
            r0 = (x0 + inset, y1, cz)
            r1 = (x1 - inset, y1, cz)
            self.add_tri_outward(mat, (x0, y0, z1), (x1, y0, z1), r1, center)
            self.add_tri_outward(mat, (x0, y0, z1), r1, r0, center)
            self.add_tri_outward(mat, (x1, y0, z0), (x0, y0, z0), r0, center)
            self.add_tri_outward(mat, (x1, y0, z0), r0, r1, center)
            self.add_tri_outward(mat, (x0, y0, z0), (x0, y0, z1), r0, center)
            self.add_tri_outward(mat, (x1, y0, z1), (x1, y0, z0), r1, center)
        else:
            inset = min(ew * 0.42, ed * 0.35)
            r0 = (cx, y1, z0 + inset)
            r1 = (cx, y1, z1 - inset)
            self.add_tri_outward(mat, (x1, y0, z1), (x1, y0, z0), r0, center)
            self.add_tri_outward(mat, (x1, y0, z1), r0, r1, center)
            self.add_tri_outward(mat, (x0, y0, z0), (x0, y0, z1), r1, center)
            self.add_tri_outward(mat, (x0, y0, z0), r1, r0, center)
            self.add_tri_outward(mat, (x0, y0, z1), (x1, y0, z1), r1, center)
            self.add_tri_outward(mat, (x1, y0, z0), (x0, y0, z0), r0, center)

    def add_pyramid(
        self,
        cx: float,
        cz: float,
        y0: float,
        w: float,
        d: float,
        h: float,
        mat: str,
    ) -> None:
        x0, x1 = cx - w * 0.5, cx + w * 0.5
        z0, z1 = cz - d * 0.5, cz + d * 0.5
        apex = (cx, y0 + h, cz)
        center = (cx, y0 + h * 0.25, cz)
        self.add_tri_outward(mat, (x0, y0, z1), (x1, y0, z1), apex, center)
        self.add_tri_outward(mat, (x1, y0, z1), (x1, y0, z0), apex, center)
        self.add_tri_outward(mat, (x1, y0, z0), (x0, y0, z0), apex, center)
        self.add_tri_outward(mat, (x0, y0, z0), (x0, y0, z1), apex, center)

    def add_prism(
        self,
        cx: float,
        cz: float,
        y0: float,
        r_bottom: float,
        r_top: float,
        h: float,
        sides: int,
        mat: str,
        *,
        cap_top: bool = True,
    ) -> None:
        y1 = y0 + h
        center = (cx, y0 + h * 0.5, cz)
        pts0 = [
            (
                cx + r_bottom * math.cos(2.0 * math.pi * i / sides),
                y0,
                cz + r_bottom * math.sin(2.0 * math.pi * i / sides),
            )
            for i in range(sides)
        ]
        pts1 = [
            (
                cx + r_top * math.cos(2.0 * math.pi * i / sides),
                y1,
                cz + r_top * math.sin(2.0 * math.pi * i / sides),
            )
            for i in range(sides)
        ]
        for i in range(sides):
            j = (i + 1) % sides
            self.add_tri_outward(mat, pts0[i], pts0[j], pts1[j], center)
            if r_top > 1e-4:
                self.add_tri_outward(mat, pts0[i], pts1[j], pts1[i], center)
        if cap_top and r_top > 1e-4:
            top_c = (cx, y1, cz)
            for i in range(sides):
                j = (i + 1) % sides
                self.add_tri_outward(mat, top_c, pts1[j], pts1[i], center)

    def add_dome(
        self,
        cx: float,
        cz: float,
        y0: float,
        radius: float,
        height: float,
        mat: str,
        *,
        sides: int = 10,
        rings: int = 4,
    ) -> None:
        center = (cx, y0, cz)
        prev_ring: list[tuple[float, float, float]] = [
            (
                cx + radius * math.cos(2.0 * math.pi * i / sides),
                y0,
                cz + radius * math.sin(2.0 * math.pi * i / sides),
            )
            for i in range(sides)
        ]
        for r in range(1, rings):
            theta = (math.pi * 0.5) * (r / rings)
            rr = radius * math.cos(theta)
            yy = y0 + height * math.sin(theta)
            curr_ring = [
                (
                    cx + rr * math.cos(2.0 * math.pi * i / sides),
                    yy,
                    cz + rr * math.sin(2.0 * math.pi * i / sides),
                )
                for i in range(sides)
            ]
            for i in range(sides):
                j = (i + 1) % sides
                self.add_tri_outward(mat, prev_ring[i], prev_ring[j], curr_ring[j], center)
                self.add_tri_outward(mat, prev_ring[i], curr_ring[j], curr_ring[i], center)
            prev_ring = curr_ring
        apex = (cx, y0 + height, cz)
        for i in range(sides):
            j = (i + 1) % sides
            self.add_tri_outward(mat, prev_ring[i], prev_ring[j], apex, center)

    def add_window_bands(
        self,
        cx: float,
        cz: float,
        y0: float,
        w: float,
        d: float,
        h: float,
        mat: str,
        *,
        floor_step: float = 2.4,
        band_h: float = 0.72,
    ) -> None:
        if h < floor_step * 1.15 or w < 1.2 or d < 1.2:
            return
        eps = 0.06
        x0, x1 = cx - w * 0.5 - eps, cx + w * 0.5 + eps
        z0, z1 = cz - d * 0.5 - eps, cz + d * 0.5 + eps
        mx = min(0.45, w * 0.14)
        mz = min(0.45, d * 0.14)
        y = y0 + floor_step * 0.72
        while y + band_h < y0 + h - 0.5:
            ya, yb = y, y + band_h
            self.add_quad(mat, (x0 + mx, ya, z1), (x1 - mx, ya, z1), (x1 - mx, yb, z1), (x0 + mx, yb, z1))
            self.add_quad(mat, (x1 - mx, ya, z0), (x0 + mx, ya, z0), (x0 + mx, yb, z0), (x1 - mx, yb, z0))
            self.add_quad(mat, (x1, ya, z1 - mz), (x1, ya, z0 + mz), (x1, yb, z0 + mz), (x1, yb, z1 - mz))
            self.add_quad(mat, (x0, ya, z0 + mz), (x0, ya, z1 - mz), (x0, yb, z1 - mz), (x0, yb, z0 + mz))
            y += floor_step

    def add_tree(self, cx: float, cz: float, y0: float, style: str, rng: np.random.Generator) -> None:
        if style == "none":
            return
        self.tree_count += 1
        scale = float(rng.uniform(0.85, 1.22))
        if style == "palm":
            trunk_h = 3.4 * scale
            self.add_prism(cx, cz, y0, 0.20 * scale, 0.12 * scale, trunk_h, 6, "bark", cap_top=False)
            top_y = y0 + trunk_h
            # 6 radiating palm fronds
            for k in range(6):
                ang = k * (math.pi / 3.0) + float(rng.uniform(-0.15, 0.15))
                ca, sa = math.cos(ang), math.sin(ang)
                px, pz = -sa * 0.30 * scale, ca * 0.30 * scale
                tip = (cx + ca * 1.9 * scale, top_y - 0.35 * scale, cz + sa * 1.9 * scale)
                mid_l = (cx + ca * 0.85 * scale + px, top_y + 0.32 * scale, cz + sa * 0.85 * scale + pz)
                mid_r = (cx + ca * 0.85 * scale - px, top_y + 0.32 * scale, cz + sa * 0.85 * scale - pz)
                base = (cx, top_y + 0.05, cz)
                self.add_tri("foliage", base, mid_r, mid_l)
                self.add_tri("foliage", mid_l, mid_r, tip)
            return

        trunk_h = 1.45 * scale
        self.add_prism(cx, cz, y0, 0.18 * scale, 0.13 * scale, trunk_h, 5, "bark", cap_top=False)
        if style == "sakura":
            self.add_prism(cx, cz, y0 + trunk_h * 0.8, 1.35 * scale, 0.95 * scale, 1.05 * scale, 7, "foliage")
            self.add_prism(cx, cz, y0 + trunk_h * 0.8 + 1.0, 0.95 * scale, 0.15 * scale, 0.85 * scale, 7, "foliage")
        else:
            self.add_prism(cx, cz, y0 + trunk_h * 0.85, 1.15 * scale, 0.72 * scale, 1.35 * scale, 6, "foliage")
            self.add_prism(cx, cz, y0 + trunk_h * 0.85 + 1.25, 0.78 * scale, 0.08 * scale, 1.15 * scale, 6, "foliage")

    def add_streetlamp(self, cx: float, cz: float, y0: float, is_lantern: bool = False) -> None:
        self.lamp_count += 1
        if is_lantern:
            self.add_prism(cx, cz, y0, 0.14, 0.11, 1.8, 4, "lamp_post", cap_top=False)
            self.add_box(cx, cz, y0 + 1.8, 0.42, 0.42, 0.56, "lamp_glow", max_seg_h=10.0)
            self.add_pyramid(cx, cz, y0 + 2.36, 0.64, 0.64, 0.28, "roof")
        else:
            self.add_prism(cx, cz, y0, 0.10, 0.07, 3.2, 5, "lamp_post", cap_top=False)
            self.add_box(cx, cz, y0 + 3.15, 0.44, 0.44, 0.30, "lamp_glow", max_seg_h=10.0)

    def build_buckets(self, materials: dict[str, MaterialSpec]) -> dict[str, MeshBucket]:
        buckets: dict[str, MeshBucket] = {}
        for mat_name in materials:
            pts = self._pos.get(mat_name)
            if not pts:
                continue
            pos = np.asarray(pts, dtype=np.float32)
            nrm = np.asarray(self._nrm[mat_name], dtype=np.float32)
            idx = np.arange(pos.shape[0], dtype=np.uint32).reshape(-1, 3)
            buckets[mat_name] = MeshBucket(positions=pos, normals=nrm, indices=idx)
        return buckets


def _build_building(
    mb: _MeshBuilder,
    preset: DistrictPreset,
    cx: float,
    cz: float,
    y0: float,
    w: float,
    d: float,
    h: float,
    rng: np.random.Generator,
) -> None:
    mb.building_count += 1
    wall_mat = str(rng.choice(["wall_a", "wall_b", "wall_c"]))
    win_mat = str(rng.choice(["window_lit", "window_cool"]))
    style = preset.style

    if style == "setback_skyscraper":
        t1_h = h * float(rng.uniform(0.55, 0.72))
        # If the small upper tier is omitted, the one remaining body
        # must still reach the planned roof carrying the penthouse.
        body_h = h if h - t1_h <= 3.0 else t1_h
        mb.add_box(cx, cz, y0, w, d, body_h, wall_mat, top_mat="roof")
        mb.add_window_bands(cx, cz, y0, w, d, body_h, win_mat, floor_step=2.5, band_h=0.78)
        mb.shadows.append(ShadowFootprint(cx, cz, w, d, h))

        rem_h = h - t1_h
        if rem_h > 3.0:
            w2, d2 = w * float(rng.uniform(0.68, 0.80)), d * float(rng.uniform(0.68, 0.80))
            mb.add_box(cx, cz, y0 + t1_h, w2, d2, rem_h, wall_mat, top_mat="roof")
            mb.add_window_bands(cx, cz, y0 + t1_h, w2, d2, rem_h, win_mat, floor_step=2.4, band_h=0.72)
            top_w, top_d = w2, d2
        else:
            top_w, top_d = w, d

        # Rooftop mechanical penthouse + antenna
        mb.add_box(cx, cz, y0 + h, top_w * 0.44, top_d * 0.44, 1.5, "roof_accent")
        if h > 22.0 and rng.random() < 0.55:
            mb.add_prism(cx, cz, y0 + h + 1.5, 0.14, 0.04, 4.2, 4, "roof_accent")
        # Vertical neon signage on lower facade
        if rng.random() < 0.60:
            sign_mat = "accent_a" if rng.random() < 0.55 else "accent_b"
            sign_h = min(t1_h * 0.55, 9.0)
            mb.add_box(cx + w * 0.5 + 0.16, cz, y0 + 2.2, 0.24, 0.85, sign_h, sign_mat, max_seg_h=12.0)

    elif style == "machiya_gable":
        mb.add_box(cx, cz, y0, w, d, h, wall_mat, top_mat="roof")
        mb.add_window_bands(cx, cz, y0, w, d, h, "window_lit", floor_step=2.2, band_h=0.68)
        roof_h = float(rng.uniform(1.6, 2.5))
        mb.add_gable_roof(cx, cz, y0 + h, w, d, roof_h, "roof", wall_mat, ridge_x=(w >= d), overhang=0.45)
        # Decorative ridge beam
        if w >= d:
            mb.add_box(cx, cz, y0 + h + roof_h - 0.08, w + 0.9, 0.28, 0.26, "roof_accent", max_seg_h=5.0)
        else:
            mb.add_box(cx, cz, y0 + h + roof_h - 0.08, 0.28, d + 0.9, 0.26, "roof_accent", max_seg_h=5.0)
        mb.shadows.append(ShadowFootprint(cx, cz, w, d, h + roof_h * 0.7))

    elif style == "art_deco_spire":
        t1 = h * 0.56
        t2 = h * 0.26
        t3 = h * 0.18
        mb.add_box(cx, cz, y0, w, d, t1, wall_mat, top_mat="roof")
        mb.add_window_bands(cx, cz, y0, w, d, t1, win_mat, floor_step=2.6, band_h=0.82)
        w2, d2 = w * 0.76, d * 0.76
        mb.add_box(cx, cz, y0 + t1, w2, d2, t2, wall_mat, top_mat="roof")
        mb.add_window_bands(cx, cz, y0 + t1, w2, d2, t2, win_mat, floor_step=2.5, band_h=0.76)
        w3, d3 = w * 0.52, d * 0.52
        mb.add_box(cx, cz, y0 + t1 + t2, w3, d3, t3, "roof_accent" if rng.random() < 0.35 else wall_mat, top_mat="roof_accent")
        spire_h = float(rng.uniform(4.5, 9.5)) if h > 20.0 else 2.2
        mb.add_pyramid(cx, cz, y0 + h, w3 * 0.65, d3 * 0.65, spire_h * 0.55, "roof_accent")
        mb.add_prism(cx, cz, y0 + h + spire_h * 0.45, 0.16, 0.03, spire_h * 0.75, 4, "roof_accent")
        mb.shadows.append(ShadowFootprint(cx, cz, w, d, h + spire_h * 0.3))

    elif style == "cyberpunk_monolith":
        t1 = h * 0.64
        t2 = h - t1
        mb.add_box(cx, cz, y0, w, d, t1, wall_mat, top_mat="roof")
        mb.add_window_bands(cx, cz, y0, w, d, t1, win_mat, floor_step=2.7, band_h=0.62)
        w2, d2 = w * 0.74, d * 0.74
        mb.add_box(cx, cz, y0 + t1, w2, d2, t2, "wall_b", top_mat="roof")
        # Glowing cyan/magenta neon crown & vertical strips
        neon_a = "accent_a" if rng.random() < 0.5 else "accent_b"
        neon_b = "accent_b" if neon_a == "accent_a" else "accent_a"
        mb.add_box(cx, cz, y0 + t1 - 0.5, w + 0.24, d + 0.24, 0.55, neon_a, top_mat="roof", max_seg_h=5.0)
        mb.add_box(cx, cz, y0 + h - 0.45, w2 + 0.24, d2 + 0.24, 0.50, neon_b, top_mat="roof", max_seg_h=5.0)
        # Vertical billboard
        mb.add_box(cx + w * 0.5 + 0.18, cz, y0 + 3.0, 0.26, min(d * 0.38, 2.2), min(t1 * 0.6, 11.0), neon_b, max_seg_h=14.0)
        # Rooftop beacon mast
        mb.add_prism(cx, cz, y0 + h, 0.22, 0.08, 4.5, 4, "roof_accent")
        mb.add_box(cx, cz, y0 + h + 4.3, 0.5, 0.5, 0.5, neon_a, max_seg_h=5.0)
        mb.shadows.append(ShadowFootprint(cx, cz, w, d, h))

    elif style == "european_pitched":
        mb.add_box(cx, cz, y0, w, d, h, wall_mat, top_mat="roof")
        mb.add_window_bands(cx, cz, y0, w, d, h, win_mat, floor_step=2.4, band_h=0.72)
        roof_h = float(rng.uniform(2.0, 3.2))
        if rng.random() < 0.55:
            mb.add_hip_roof(cx, cz, y0 + h, w, d, roof_h, "roof", overhang=0.30)
        else:
            mb.add_gable_roof(cx, cz, y0 + h, w, d, roof_h, "roof", wall_mat, ridge_x=(w >= d), overhang=0.28)
        mb.shadows.append(ShadowFootprint(cx, cz, w, d, h + roof_h * 0.7))

    else:  # desert_terraced
        t1 = h * 0.62
        mb.add_box(cx, cz, y0, w, d, t1, wall_mat, top_mat="roof")
        mb.add_window_bands(cx, cz, y0, w, d, t1, "window_lit", floor_step=2.6, band_h=0.52)
        # Parapet rim + offset upper terrace
        ox = float(rng.uniform(-w * 0.14, w * 0.14))
        oz = float(rng.uniform(-d * 0.14, d * 0.14))
        w2, d2 = w * 0.62, d * 0.62
        mb.add_box(cx + ox, cz + oz, y0 + t1, w2, d2, h - t1, "wall_c", top_mat="roof")
        if rng.random() < 0.38:
            dom_r = min(w2, d2) * 0.38
            mb.add_dome(cx + ox, cz + oz, y0 + h, dom_r, dom_r * 1.15, "roof_accent")
        mb.shadows.append(ShadowFootprint(cx, cz, w, d, h))


def generate_city(params: CityParams | None = None) -> CityMesh:
    """Generate a deterministic procedural 3D city mesh from a preset and seed."""
    p = params or CityParams()
    preset = get_preset(p.preset)
    for value in (p.seed, p.grid_size):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, np.integer))):
            raise ValueError("Seed and grid size must be integers")
    if (p.density is not None and not math.isfinite(p.density)) or not math.isfinite(p.height_scale):
        raise ValueError("Density and height scale must be finite")
    seed = preset.default_seed if p.seed is None else int(p.seed)
    grid_size = preset.default_grid if p.grid_size is None else max(2, min(10, int(p.grid_size)))
    density = preset.density if p.density is None else max(0.2, min(1.0, float(p.density)))
    height_scale = max(0.35, min(2.5, float(p.height_scale)))
    time_of_day = preset.default_time if p.time_of_day is None else p.time_of_day.strip().lower()

    if time_of_day not in TIME_OF_DAY:
        raise ValueError("Unknown time of day")
    rng = np.random.default_rng(seed)
    mb = _MeshBuilder()

    # Compute block centers along X and Z with wider arterial avenues at center
    mid_idx = grid_size // 2
    road_widths_x = [
        preset.avenue_width if i == mid_idx else preset.road_width for i in range(grid_size + 1)
    ]
    road_widths_z = [
        preset.avenue_width if j == mid_idx else preset.road_width for j in range(grid_size + 1)
    ]

    total_x = grid_size * preset.block_size + sum(road_widths_x)
    total_z = grid_size * preset.block_size + sum(road_widths_z)

    # Base ground & road deck
    margin = 4.5
    mb.add_box(0.0, 0.0, -0.8, total_x + margin * 2, total_z + margin * 2, 0.8, "ground", max_seg_h=10.0)
    mb.add_box(0.0, 0.0, 0.0, total_x, total_z, 0.08, "road", max_seg_h=10.0)

    # Compute block X/Z origins
    x_starts: list[float] = []
    cur_x = -total_x * 0.5
    for i in range(grid_size):
        cur_x += road_widths_x[i]
        x_starts.append(cur_x)
        cur_x += preset.block_size

    z_starts: list[float] = []
    cur_z = -total_z * 0.5
    for j in range(grid_size):
        cur_z += road_widths_z[j]
        z_starts.append(cur_z)
        cur_z += preset.block_size

    # Road centerlines (dash markings) & Kyoto canal
    road_centers_x: list[float] = []
    cur_x = -total_x * 0.5
    for i in range(grid_size + 1):
        road_centers_x.append(cur_x + road_widths_x[i] * 0.5)
        cur_x += road_widths_x[i] + (preset.block_size if i < grid_size else 0.0)

    road_centers_z: list[float] = []
    cur_z = -total_z * 0.5
    for j in range(grid_size + 1):
        road_centers_z.append(cur_z + road_widths_z[j] * 0.5)
        cur_z += road_widths_z[j] + (preset.block_size if j < grid_size else 0.0)

    canal_x = road_centers_x[mid_idx] if preset.has_canal else None
    if canal_x is not None:
        canal_w = road_widths_x[mid_idx] * 0.72
        mb.add_box(canal_x, 0.0, 0.09, canal_w, total_z, 0.05, "water", max_seg_h=5.0)
        # Arched wooden bridges across the canal at cross streets
        for rz in road_centers_z[1:-1]:
            mb.add_box(canal_x, rz, 0.16, canal_w + 1.2, 2.4, 0.36, "bridge", max_seg_h=5.0)
            mb.add_box(canal_x, rz - 1.1, 0.52, canal_w + 1.2, 0.16, 0.42, "accent_a", max_seg_h=5.0)
            mb.add_box(canal_x, rz + 1.1, 0.52, canal_w + 1.2, 0.16, 0.42, "accent_a", max_seg_h=5.0)
    else:
        # Subtle road lane dashes along central avenues
        ax = road_centers_x[mid_idx]
        az = road_centers_z[mid_idx]
        for k in np.linspace(-total_z * 0.46, total_z * 0.46, max(8, grid_size * 4)):
            mb.add_box(ax, float(k), 0.085, 0.22, 1.8, 0.02, "road_marking", max_seg_h=5.0)
        for k in np.linspace(-total_x * 0.46, total_x * 0.46, max(8, grid_size * 4)):
            mb.add_box(float(k), az, 0.085, 1.8, 0.22, 0.02, "road_marking", max_seg_h=5.0)

    # Track tower roofs for cyberpunk skybridges
    block_towers: dict[tuple[int, int], tuple[float, float, float]] = {}

    for i, bx0 in enumerate(x_starts):
        for j, bz0 in enumerate(z_starts):
            mb.block_count += 1
            bcx = bx0 + preset.block_size * 0.5
            bcz = bz0 + preset.block_size * 0.5
            is_center = i == mid_idx and j == mid_idx

            # Sidewalk slab for every block
            mb.add_box(bcx, bcz, 0.08, preset.block_size, preset.block_size, 0.22, "sidewalk", max_seg_h=5.0)
            y_base = 0.30

            # Streetlamps at alternating block corners
            is_lantern = preset.id == "kyoto-machiya"
            inset = preset.block_size * 0.46
            if (i + j) % 2 == 0:
                mb.add_streetlamp(bcx - inset, bcz - inset, y_base, is_lantern=is_lantern)
                mb.add_streetlamp(bcx + inset, bcz + inset, y_base, is_lantern=is_lantern)

            # Special central landmark block
            if is_center and preset.has_central_park:
                mb.add_box(bcx, bcz, y_base, preset.block_size - 1.4, preset.block_size - 1.4, 0.08, "grass", max_seg_h=5.0)
                mb.add_box(bcx, bcz, y_base + 0.08, 1.8, preset.block_size - 1.4, 0.04, "plaza", max_seg_h=5.0)
                mb.add_box(bcx, bcz, y_base + 0.08, preset.block_size - 1.4, 1.8, 0.04, "plaza", max_seg_h=5.0)
                mb.add_box(bcx, bcz, y_base + 0.08, 3.4, 3.4, 0.14, "water", max_seg_h=5.0)
                for ox in (-3.8, 3.8):
                    for oz in (-3.8, 3.8):
                        mb.add_tree(bcx + ox, bcz + oz, y_base + 0.08, preset.tree_style, rng)
                continue

            if is_center and preset.has_central_plaza:
                mb.add_box(bcx, bcz, y_base, preset.block_size - 0.8, preset.block_size - 0.8, 0.08, "plaza", max_seg_h=5.0)
                if preset.id == "european-oldtown":
                    # Iconic clocktower landmark in the cobblestone square
                    tower_h = 16.5 * height_scale
                    mb.add_box(bcx, bcz, y_base + 0.08, 4.0, 4.0, tower_h, "wall_a", top_mat="roof_accent")
                    mb.add_box(bcx, bcz, y_base + tower_h - 3.2, 4.18, 1.6, 1.6, "accent_a", max_seg_h=5.0)
                    mb.add_box(bcx, bcz, y_base + tower_h - 3.2, 1.6, 4.18, 1.6, "accent_a", max_seg_h=5.0)
                    mb.add_pyramid(bcx, bcz, y_base + tower_h + 0.08, 4.2, 4.2, 5.8 * height_scale, "roof_accent")
                    mb.shadows.append(ShadowFootprint(bcx, bcz, 4.0, 4.0, tower_h + 4.5))
                    mb.building_count += 1
                    for ox in (-4.4, 4.4):
                        for oz in (-4.4, 4.4):
                            mb.add_tree(bcx + ox, bcz + oz, y_base + 0.08, preset.tree_style, rng)
                else:
                    # Desert oasis sanctuary dome + turquoise water basin + palms
                    mb.add_box(bcx, bcz + 2.4, y_base + 0.08, 6.2, 4.2, 0.12, "water", max_seg_h=5.0)
                    mb.add_box(bcx, bcz - 2.4, y_base + 0.08, 5.4, 4.4, 5.4 * height_scale, "wall_c", top_mat="roof")
                    mb.add_dome(bcx, bcz - 2.4, y_base + 0.08 + 5.4 * height_scale, 2.2, 2.6 * height_scale, "roof_accent")
                    mb.shadows.append(ShadowFootprint(bcx, bcz - 2.4, 5.4, 4.4, 7.6 * height_scale))
                    mb.building_count += 1
                    for px, pz in ((-4.6, 2.8), (4.6, 2.8), (-4.4, -0.4), (4.4, -0.4)):
                        mb.add_tree(bcx + px, bcz + pz, y_base + 0.08, "palm", rng)
                continue

            # Distance from district center modulates skyline height (CBD falloff)
            dist_norm = math.hypot(i - mid_idx, j - mid_idx) / max(1.0, mid_idx * 1.42)
            skyline_factor = max(0.45, 1.15 - 0.55 * dist_norm)

            # Subdivide block into 2x2 parcels
            sub = 2
            pad = 1.0
            parcel_span = (preset.block_size - pad * 2.0) / sub
            tallest_in_block = 0.0
            for si in range(sub):
                for sj in range(sub):
                    pcx = bcx - (preset.block_size * 0.5 - pad) + (si + 0.5) * parcel_span
                    pcz = bcz - (preset.block_size * 0.5 - pad) + (sj + 0.5) * parcel_span

                    if rng.random() > density:
                        # Pocket park / courtyard tree
                        if rng.random() < preset.tree_density:
                            mb.add_box(pcx, pcz, y_base, parcel_span * 0.86, parcel_span * 0.86, 0.06, "grass", max_seg_h=5.0)
                            mb.add_tree(pcx, pcz, y_base + 0.06, preset.tree_style, rng)
                        continue

                    bw = parcel_span * float(rng.uniform(0.72, 0.88))
                    bd = parcel_span * float(rng.uniform(0.72, 0.88))
                    raw_h = float(rng.uniform(preset.min_height, preset.max_height)) * skyline_factor
                    bh = max(2.8, raw_h * height_scale)
                    _build_building(mb, preset, pcx, pcz, y_base, bw, bd, bh, rng)
                    if bh > tallest_in_block:
                        tallest_in_block = bh
                        block_towers[(i, j)] = (pcx, pcz, bh)

            # Occasional sidewalk trees along block edges
            if preset.tree_style != "none" and rng.random() < preset.tree_density * 0.55:
                mb.add_tree(bcx, bcz - preset.block_size * 0.44, y_base, preset.tree_style, rng)

    # Elevated skybridges spanning avenues for cyberpunk-neon
    if preset.has_skybridges:
        for (i, j), (x0, z0, h0) in block_towers.items():
            if (i + 1, j) in block_towers and rng.random() < 0.48:
                x1, z1, h1 = block_towers[(i + 1, j)]
                by = min(h0, h1) * float(rng.uniform(0.45, 0.72))
                if by > 6.5:
                    span = abs(x1 - x0)
                    mb.add_box((x0 + x1) * 0.5, (z0 + z1) * 0.5, by, span, 1.5, 1.25, "bridge", max_seg_h=5.0)
                    mb.add_box((x0 + x1) * 0.5, (z0 + z1) * 0.5, by + 0.35, span, 1.62, 0.32, "accent_b", max_seg_h=5.0)

    buckets = mb.build_buckets(preset.palette)

    all_pos = [b.positions for b in buckets.values() if b.vertex_count > 0]
    stacked = np.concatenate(all_pos, axis=0)
    bmin = tuple(float(v) for v in stacked.min(axis=0))
    bmax = tuple(float(v) for v in stacked.max(axis=0))

    stats = CityStats(
        preset=preset.id,
        seed=seed,
        grid_size=grid_size,
        vertex_count=sum(b.vertex_count for b in buckets.values()),
        triangle_count=sum(b.triangle_count for b in buckets.values()),
        building_count=mb.building_count,
        tree_count=mb.tree_count,
        lamp_count=mb.lamp_count,
        block_count=mb.block_count,
        bounds_min=(bmin[0], bmin[1], bmin[2]),
        bounds_max=(bmax[0], bmax[1], bmax[2]),
    )

    resolved_params = CityParams(
        preset=preset.id,
        seed=seed,
        grid_size=grid_size,
        density=density,
        height_scale=height_scale,
        time_of_day=time_of_day,
    )
    return CityMesh(
        preset=preset,
        params=resolved_params,
        time_of_day=time_of_day,
        materials=dict(preset.palette),
        primitives=buckets,
        shadows=mb.shadows,
        stats=stats,
    )
