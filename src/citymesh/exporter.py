"""Binary glTF 2.0 (.glb) and Wavefront (.obj + .mtl) mesh exporters."""

from __future__ import annotations

import io
import json
import os
import shutil
import struct
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from .generator import CityMesh

GLB_MAGIC = b"glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942


def _pad4(data: bytes, pad_byte: bytes) -> bytes:
    rem = len(data) % 4
    if rem == 0:
        return data
    return data + pad_byte * (4 - rem)


def _component(value: str) -> bool:
    return (isinstance(value, str) and value not in ("", ".", "..")
            and not value.startswith("-")
            and not any(ch.isspace() or ch in "/\\:#" or ord(ch) < 32 for ch in value))


def _geometry(city: CityMesh):
    """Validate the same rounded geometry and material data for GLB and OBJ."""
    if not _component(city.preset.id) or type(city.params.seed) is not int:
        raise ValueError("Invalid preset or seed")
    found = False
    for mat_name, bucket in city.primitives.items():
        if not bucket.vertex_count and not bucket.triangle_count:
            continue
        if not bucket.vertex_count or not bucket.triangle_count:
            raise ValueError(f"Incomplete triangle geometry for {mat_name}")
        spec = city.materials.get(mat_name)
        if not _component(mat_name) or spec is None or spec.name != mat_name:
            raise ValueError("Expected matching material names")
        channels = (*spec.color, *spec.emissive, spec.roughness, spec.metallic)
        if len(spec.color) != 3 or len(spec.emissive) != 3 or not all(0 <= c <= 1 for c in channels):
            raise ValueError(f"Invalid material factors for {mat_name}")
        with np.errstate(over="ignore"):
            pos = np.ascontiguousarray(bucket.positions, dtype="<f4")
            nrm = np.ascontiguousarray(bucket.normals, dtype="<f4")
        if (pos.ndim != 2 or pos.shape[1] != 3 or nrm.shape != pos.shape
                or not np.isfinite(pos).all() or not np.isfinite(nrm).all()):
            raise ValueError(f"Invalid positions or normals for {mat_name}")
        if not np.allclose(np.linalg.norm(nrm.astype(float), axis=1), 1, atol=1e-4):
            raise ValueError(f"Expected unit normals for {mat_name}")
        triangles = bucket.indices
        if (triangles.ndim != 2 or triangles.shape[1] != 3
                or triangles.dtype.kind not in "iu" or triangles.min() < 0
                or triangles.max() >= len(pos)):
            raise ValueError(f"Invalid triangle indices for {mat_name}")
        points = pos.astype(float)
        a, b, c = points[triangles].transpose(1, 0, 2)
        if np.any(np.all(np.cross(b - a, c - a) == 0, axis=1)):
            raise ValueError(f"Degenerate triangle in {mat_name}")
        found = True
        yield spec, pos, nrm, triangles
    if not found:
        raise ValueError("No triangle geometry to export")


def build_glb_bytes(city: CityMesh) -> bytes:
    """Serialize a CityMesh into a spec-compliant binary glTF 2.0 (.glb) payload."""
    bin_parts: list[bytes] = []
    bin_offset = 0
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    materials_gltf: list[dict[str, Any]] = []
    primitives_gltf: list[dict[str, Any]] = []

    def append_buffer(raw: bytes, target: int) -> int:
        nonlocal bin_offset
        aligned = _pad4(raw, b"\x00")
        bv_idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": bin_offset,
                "byteLength": len(raw),
                "target": target,
            }
        )
        bin_parts.append(aligned)
        bin_offset += len(aligned)
        return bv_idx

    for spec, pos, nrm, triangles in _geometry(city):
        mat_idx = len(materials_gltf)
        mat_obj: dict[str, Any] = {
            "name": spec.name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [
                    round(spec.color[0], 4),
                    round(spec.color[1], 4),
                    round(spec.color[2], 4),
                    1.0,
                ],
                "metallicFactor": round(spec.metallic, 4),
                "roughnessFactor": round(spec.roughness, 4),
            },
            "doubleSided": False,
        }
        if any(c > 0.0 for c in spec.emissive):
            mat_obj["emissiveFactor"] = [
                round(spec.emissive[0], 4),
                round(spec.emissive[1], 4),
                round(spec.emissive[2], 4),
            ]
        materials_gltf.append(mat_obj)

        idx = np.ascontiguousarray(triangles.reshape(-1), dtype="<u4")

        pos_bv = append_buffer(pos.tobytes(), target=34962)  # ARRAY_BUFFER
        nrm_bv = append_buffer(nrm.tobytes(), target=34962)  # ARRAY_BUFFER
        idx_bv = append_buffer(idx.tobytes(), target=34963)  # ELEMENT_ARRAY_BUFFER

        pos_min = [float(v) for v in pos.min(axis=0)]
        pos_max = [float(v) for v in pos.max(axis=0)]

        pos_acc = len(accessors)
        accessors.append(
            {
                "bufferView": pos_bv,
                "byteOffset": 0,
                "componentType": 5126,  # FLOAT
                "count": int(pos.shape[0]),
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            }
        )
        nrm_acc = len(accessors)
        accessors.append(
            {
                "bufferView": nrm_bv,
                "byteOffset": 0,
                "componentType": 5126,  # FLOAT
                "count": int(nrm.shape[0]),
                "type": "VEC3",
            }
        )
        idx_acc = len(accessors)
        accessors.append(
            {
                "bufferView": idx_bv,
                "byteOffset": 0,
                "componentType": 5125,  # UNSIGNED_INT
                "count": int(idx.shape[0]),
                "type": "SCALAR",
                "min": [int(idx.min())],
                "max": [int(idx.max())],
            }
        )

        primitives_gltf.append(
            {
                "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc},
                "indices": idx_acc,
                "material": mat_idx,
                "mode": 4,  # TRIANGLES
            }
        )

    bin_blob = b"".join(bin_parts)
    gltf: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "citymesh 1.0.0 (MIT)",
            "extras": {
                "preset": city.preset.id,
                "seed": city.params.seed,
                "grid_size": city.params.grid_size,
                "density": city.params.density,
                "height_scale": city.params.height_scale,
                "time_of_day": city.time_of_day,
                "buildings": city.stats.building_count,
                "triangles": city.stats.triangle_count,
            },
        },
        "scene": 0,
        "scenes": [{"name": f"citymesh_{city.preset.id}", "nodes": [0]}],
        "nodes": [{"name": f"{city.preset.id}_seed_{city.params.seed}", "mesh": 0}],
        "meshes": [{"name": f"{city.preset.id}_mesh", "primitives": primitives_gltf}],
        "materials": materials_gltf,
        "bufferViews": buffer_views,
        "accessors": accessors,
        "buffers": [{"byteLength": len(bin_blob)}],
    }

    json_bytes = _pad4(json.dumps(gltf, allow_nan=False, separators=(",", ":")).encode("utf-8"), b" ")
    bin_bytes = _pad4(bin_blob, b"\x00")

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<4sII", GLB_MAGIC, GLB_VERSION, total_length)
    json_chunk = struct.pack("<II", len(json_bytes), CHUNK_JSON) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_bytes), CHUNK_BIN) + bin_bytes
    return header + json_chunk + bin_chunk


def _uint(value: Any, label: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < int(positive):
        raise ValueError(f"Invalid {label}")
    return value


def _objects(value: Any, label: str) -> list[dict]:
    if not isinstance(value, list) or not value or any(not isinstance(v, dict) for v in value):
        raise ValueError(f"Missing or malformed {label}")
    return value


def _check_geometry(gltf: dict, blob: memoryview) -> None:
    """Check the packed triangle data layout that Citymesh emits."""
    buffers = _objects(gltf.get("buffers"), "buffers")
    length = _uint(buffers[0].get("byteLength"), "buffer length", positive=True)
    if len(buffers) != 1 or "uri" in buffers[0] or not 0 <= len(blob) - length <= 3:
        raise ValueError("Expected one embedded buffer matching the BIN chunk")
    views = _objects(gltf.get("bufferViews"), "bufferViews")
    for view in views:
        start = _uint(view.get("byteOffset", 0), "view offset")
        size = _uint(view.get("byteLength"), "view length", positive=True)
        if _uint(view.get("buffer"), "buffer") != 0 or start + size > length:
            raise ValueError("bufferView exceeds embedded buffer")

    accessors = _objects(gltf.get("accessors"), "accessors")
    components = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}

    def array(ref: Any, role: str) -> np.ndarray:
        idx = _uint(ref, f"{role} accessor")
        if idx >= len(accessors):
            raise ValueError(f"Missing {role} accessor")
        acc = accessors[idx]
        view_id = _uint(acc.get("bufferView"), "bufferView")
        if view_id >= len(views) or "sparse" in acc:
            raise ValueError(f"Expected a dense {role} bufferView")
        view = views[view_id]
        comp = _uint(acc.get("componentType"), "componentType")
        is_index = role == "indices"
        if comp not in components or (comp == 5126) == is_index:
            raise ValueError(f"Invalid {role} component type")
        if acc.get("type") != ("SCALAR" if is_index else "VEC3"):
            raise ValueError(f"Invalid {role} shape")
        dtype = np.dtype(components[comp])
        width = 1 if is_index else 3
        step = width * dtype.itemsize
        count = _uint(acc.get("count"), "accessor count", positive=True)
        offset = _uint(acc.get("byteOffset", 0), "accessor offset")
        stride = _uint(view.get("byteStride", step), "byteStride", positive=True)
        absolute = view.get("byteOffset", 0) + offset
        if stride < step or stride % dtype.itemsize or absolute % dtype.itemsize:
            raise ValueError(f"Invalid {role} stride or alignment")
        if offset + (count - 1) * stride + step > view["byteLength"]:
            raise ValueError(f"{role} accessor exceeds its bufferView")
        values = np.ndarray((count, width), dtype=dtype, buffer=blob,
                            offset=absolute, strides=(stride, dtype.itemsize))
        if not is_index and not np.isfinite(values).all():
            raise ValueError(f"Non-finite {role} data")
        if role == "NORMAL" and not np.allclose(np.linalg.norm(values.astype(float), axis=1), 1, atol=1e-4):
            raise ValueError("Expected unit NORMAL vectors")
        if role == "POSITION":
            for field, actual in (("min", values.min(axis=0)), ("max", values.max(axis=0))):
                bounds = acc.get(field)
                if (not isinstance(bounds, list) or len(bounds) != 3
                        or any(type(v) not in (int, float) for v in bounds)
                        or not np.array_equal(np.asarray(bounds, dtype="<f4"), actual)):
                    raise ValueError(f"POSITION {field} does not match the vertices")
        return values

    for mesh in _objects(gltf.get("meshes"), "meshes"):
        for prim in _objects(mesh.get("primitives"), "primitives"):
            attrs = prim.get("attributes")
            if not isinstance(attrs, dict) or prim.get("mode", 4) != 4:
                raise ValueError("Expected triangle attributes")
            pos = array(attrs.get("POSITION"), "POSITION")
            if "NORMAL" in attrs and len(array(attrs["NORMAL"], "NORMAL")) != len(pos):
                raise ValueError("Position and normal counts differ")
            if "indices" in prim:
                indices = array(prim["indices"], "indices")
                if len(indices) % 3 or int(indices.max()) >= len(pos):
                    raise ValueError("Invalid triangle indices")
            elif len(pos) % 3:
                raise ValueError("Incomplete triangle")



def validate_glb(data: bytes) -> dict[str, Any]:
    """Validate Citymesh triangle data and return the parsed glTF 2.0 header."""
    if len(data) < 20:
        raise ValueError("GLB payload too short")
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic: {magic!r}")
    if version != GLB_VERSION:
        raise ValueError(f"Unsupported GLB version: {version}")
    if total_len != len(data):
        raise ValueError(f"GLB length mismatch: header={total_len}, actual={len(data)}")

    offset = 12
    json_len, json_type = struct.unpack_from("<II", data, offset)
    offset += 8
    if json_type != CHUNK_JSON:
        raise ValueError(f"First chunk must be JSON, got {json_type:#x}")
    if json_len % 4 != 0:
        raise ValueError("JSON chunk is not 4-byte aligned")
    if offset + json_len + 8 > total_len:
        raise ValueError("Missing or truncated BIN header")
    gltf = json.loads(data[offset : offset + json_len].decode("utf-8"))
    if not isinstance(gltf, dict) or not isinstance(gltf.get("asset"), dict):
        raise ValueError("Invalid glTF asset")
    offset += json_len

    bin_len, bin_type = struct.unpack_from("<II", data, offset)
    offset += 8
    if bin_type != CHUNK_BIN:
        raise ValueError(f"Second chunk must be BIN, got {bin_type:#x}")
    if bin_len % 4 != 0:
        raise ValueError("BIN chunk is not 4-byte aligned")
    if offset + bin_len != total_len:
        raise ValueError("BIN chunk does not match total GLB length")

    if gltf.get("asset", {}).get("version") != "2.0":
        raise ValueError("glTF asset.version must be '2.0'")
    _check_geometry(gltf, memoryview(data)[offset:])
    return gltf


def build_obj_mtl_strings(city: CityMesh, mtl_filename: str) -> tuple[str, str]:
    """Serialize a CityMesh to Wavefront OBJ and MTL text strings."""
    if not _component(mtl_filename) or not mtl_filename.lower().endswith(".mtl"):
        raise ValueError("Use a sibling .mtl filename without spaces, # or path separators")
    parts = list(_geometry(city))
    mtl_lines = [
        f"# citymesh 1.0.0 MTL — preset={city.preset.id} seed={city.params.seed}",
        "",
    ]
    for spec, *_ in parts:
        r, g, b = spec.color
        er, eg, eb = spec.emissive
        spec_val = 0.08 + 0.65 * spec.metallic
        ns = max(10.0, (1.0 - spec.roughness) * 200.0)
        mtl_lines.extend(
            [
                f"newmtl {spec.name}",
                f"Ka {r * 0.2:.9g} {g * 0.2:.9g} {b * 0.2:.9g}",
                f"Kd {r:.9g} {g:.9g} {b:.9g}",
                f"Ks {spec_val:.9g} {spec_val:.9g} {spec_val:.9g}",
                f"Ke {er:.9g} {eg:.9g} {eb:.9g}",
                f"Ns {ns:.1f}",
                "d 1.0",
                "illum 2",
                "",
            ]
        )

    obj_lines = [
        f"# citymesh 1.0.0 OBJ — preset={city.preset.id} seed={city.params.seed}",
        f"# vertices={city.stats.vertex_count} triangles={city.stats.triangle_count}",
        "# units=m up=Y coordinates=right-handed",
        f"mtllib {mtl_filename}",
        f"o citymesh_{city.preset.id}",
        "",
    ]

    v_offset = 1
    for spec, pos, nrm, idx in parts:
        obj_lines.append(f"g {spec.name}")
        obj_lines.append(f"usemtl {spec.name}")
        for i in range(pos.shape[0]):
            obj_lines.append(f"v {pos[i, 0]:.9g} {pos[i, 1]:.9g} {pos[i, 2]:.9g}")
        for i in range(nrm.shape[0]):
            obj_lines.append(f"vn {nrm[i, 0]:.9g} {nrm[i, 1]:.9g} {nrm[i, 2]:.9g}")
        for i in range(idx.shape[0]):
            a = int(idx[i, 0]) + v_offset
            b = int(idx[i, 1]) + v_offset
            c = int(idx[i, 2]) + v_offset
            obj_lines.append(f"f {a}//{a} {b}//{b} {c}//{c}")
        v_offset += int(pos.shape[0])
        obj_lines.append("")

    return "\n".join(obj_lines), "\n".join(mtl_lines)


def build_obj_zip(city: CityMesh) -> bytes:
    """Return a reproducible archive containing one matching pair of siblings."""
    name = f"{city.preset.id}_s{city.stats.seed}"
    obj, mtl = build_obj_mtl_strings(city, name + ".mtl")
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for suffix, text in ((".obj", obj), (".mtl", mtl)):
            entry = zipfile.ZipInfo(name + suffix)
            archive.writestr(entry, text, compress_type=zipfile.ZIP_DEFLATED)
    return data.getvalue()


def _commit(outputs: dict[Path, bytes], overwrite: bool) -> None:
    """Stage an export together and restore touched siblings on write errors."""
    parent = next(iter(outputs)).parent
    parent.mkdir(parents=True, exist_ok=True)
    for path in outputs:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Expected a regular destination file at {path}")
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} already exists. Use --force to replace it.")
    with tempfile.TemporaryDirectory(dir=parent, prefix=".citymesh-") as temp:
        staged = {}
        backups = {}
        for index, (path, data) in enumerate(outputs.items()):
            stage = Path(temp) / f"file-{index}"
            stage.write_bytes(data)
            staged[path] = stage
            if overwrite and path.exists():
                backups[path] = Path(temp) / f"backup-{index}"
                shutil.copy2(path, backups[path])
        installed = []
        try:
            for path, stage in staged.items():
                if overwrite:
                    os.replace(stage, path)
                else:
                    os.link(stage, path)
                installed.append(path)
        except BaseException:
            for path in reversed(installed):
                if path in backups:
                    os.replace(backups[path], path)
                else:
                    path.unlink()
            raise


def export_city(city: CityMesh, path: str | Path, *, fmt: str | None = None,
                overwrite: bool = True) -> tuple[Path, ...]:
    """Export glb, obj or both. With no extension or format, default to GLB."""
    out = Path(path)
    ext = out.suffix.lower()
    kind = fmt or ext[1:] or "glb"
    if (not out.name or ext not in ("", ".glb", ".obj") or kind not in ("glb", "obj", "both")
            or (ext and kind != "both" and ext != "." + kind)):
        raise ValueError("Use .glb or .obj matching the requested format")
    files = {}
    if kind in ("glb", "both"):
        files[out if ext == ".glb" else out.with_suffix(".glb")] = build_glb_bytes(city)
    if kind in ("obj", "both"):
        obj = out if ext == ".obj" else out.with_suffix(".obj")
        mtl = obj.with_suffix(".mtl")
        model, library = build_obj_mtl_strings(city, mtl.name)
        files[obj] = model.encode()
        files[mtl] = library.encode()
    _commit(files, overwrite)
    return tuple(files)


def export_glb(city: CityMesh, path: str | Path, *, overwrite: bool = True) -> Path:
    """Write a CityMesh to a binary glTF 2.0 (.glb) file."""
    return export_city(city, path, fmt="glb", overwrite=overwrite)[0]


def export_obj_mtl(city: CityMesh, obj_path: str | Path, *, overwrite: bool = True) -> tuple[Path, Path]:
    """Write Wavefront .obj and .mtl files as sibling files."""
    obj, mtl = export_city(city, obj_path, fmt="obj", overwrite=overwrite)
    return obj, mtl
