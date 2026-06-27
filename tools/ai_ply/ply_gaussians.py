#!/usr/bin/env python3
"""Utilities shared by the Plant Motion GS PLY-only AI pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import math

import numpy as np
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814


@dataclass
class GaussianCloud:
    xyz: np.ndarray
    rgb: np.ndarray
    opacity: np.ndarray
    scales: np.ndarray
    quats_wxyz: np.ndarray
    source_ids: np.ndarray
    source_count: int

    def id_to_row(self) -> np.ndarray:
        out = np.full((self.source_count,), -1, dtype=np.int64)
        out[self.source_ids] = np.arange(self.source_ids.size, dtype=np.int64)
        return out


def _field_names(vertex) -> set[str]:
    return set(vertex.data.dtype.names or [])


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    pos = x >= 0
    out = np.empty_like(x)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def load_gaussian_ply(
    path: str | Path,
    *,
    scale_mode: str = "auto",
    opacity_mode: str = "auto",
    min_opacity: float = 0.0,
) -> GaussianCloud:
    ply = PlyData.read(str(path))
    if "vertex" not in ply:
        raise ValueError("PLY has no vertex element")
    vertex = ply["vertex"]
    names = _field_names(vertex)
    for key in ("x", "y", "z"):
        if key not in names:
            raise ValueError(f"PLY vertex is missing {key!r}")

    source_count = len(vertex.data)
    source_ids = np.arange(source_count, dtype=np.int64)
    xyz = np.stack([vertex.data["x"], vertex.data["y"], vertex.data["z"]], axis=1).astype(np.float32)

    if {"red", "green", "blue"}.issubset(names):
        rgb_raw = np.stack([vertex.data["red"], vertex.data["green"], vertex.data["blue"]], axis=1).astype(np.float32)
        if float(np.nanmax(rgb_raw)) > 1.5:
            rgb_raw /= 255.0
        rgb = np.clip(rgb_raw, 0.0, 1.0)
    elif {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(names):
        dc = np.stack([vertex.data["f_dc_0"], vertex.data["f_dc_1"], vertex.data["f_dc_2"]], axis=1).astype(np.float32)
        rgb = np.clip(0.5 + SH_C0 * dc, 0.0, 1.0)
    else:
        rgb = np.tile(np.array([[0.24, 0.58, 0.20]], dtype=np.float32), (source_count, 1))

    if "opacity" in names:
        opacity_raw = np.asarray(vertex.data["opacity"], dtype=np.float32)
        mode = opacity_mode
        if mode == "auto":
            mode = "linear" if np.nanmin(opacity_raw) >= 0.0 and np.nanmax(opacity_raw) <= 1.0 else "logit"
        if mode == "logit":
            opacity = sigmoid(opacity_raw)
        elif mode == "linear":
            opacity = np.clip(opacity_raw, 0.0, 1.0)
        else:
            raise ValueError("opacity_mode must be auto, logit, or linear")
    elif "alpha" in names:
        opacity = np.asarray(vertex.data["alpha"], dtype=np.float32)
        if float(np.nanmax(opacity)) > 1.5:
            opacity /= 255.0
        opacity = np.clip(opacity, 0.0, 1.0)
    else:
        opacity = np.ones((source_count,), dtype=np.float32)

    if {"scale_0", "scale_1", "scale_2"}.issubset(names):
        raw_scales = np.stack([vertex.data["scale_0"], vertex.data["scale_1"], vertex.data["scale_2"]], axis=1).astype(np.float32)
        mode = scale_mode
        if mode == "auto":
            mode = "log" if float(np.nanpercentile(raw_scales, 5)) < 0.0 else "linear"
        if mode == "log":
            scales = np.exp(np.clip(raw_scales, -20.0, 10.0))
        elif mode == "linear":
            scales = np.maximum(raw_scales, 1e-8)
        else:
            raise ValueError("scale_mode must be auto, log, or linear")
    else:
        diag = float(np.linalg.norm(np.nanmax(xyz, axis=0) - np.nanmin(xyz, axis=0)))
        s = max(diag * 0.0015, 1e-5)
        scales = np.full((source_count, 3), s, dtype=np.float32)

    if {"rot_0", "rot_1", "rot_2", "rot_3"}.issubset(names):
        quats = np.stack([vertex.data["rot_0"], vertex.data["rot_1"], vertex.data["rot_2"], vertex.data["rot_3"]], axis=1).astype(np.float32)
        quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8)
    else:
        quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (source_count, 1))

    good = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(rgb).all(axis=1)
        & np.isfinite(opacity)
        & np.isfinite(scales).all(axis=1)
        & np.isfinite(quats).all(axis=1)
        & (opacity >= float(min_opacity))
        & (scales > 0).all(axis=1)
    )

    return GaussianCloud(
        xyz=xyz[good],
        rgb=rgb[good].astype(np.float32),
        opacity=opacity[good].astype(np.float32),
        scales=scales[good].astype(np.float32),
        quats_wxyz=quats[good].astype(np.float32),
        source_ids=source_ids[good].astype(np.int64),
        source_count=source_count,
    )


def rotation_matrix_xyz(deg: Iterable[float]) -> np.ndarray:
    rx, ry, rz = [math.radians(float(d)) for d in deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rxm = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    rym = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rzm = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (rzm @ rym @ rxm).astype(np.float32)


def matrix_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    m = np.asarray(r, dtype=np.float64)
    tr = float(np.trace(m))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float32)
    return q / max(float(np.linalg.norm(q)), 1e-8)


def quat_multiply_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(np.asarray(a), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b), -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def apply_transform(cloud: GaussianCloud, rotation_deg: list[float] | None, scale: float, translate: list[float] | None) -> GaussianCloud:
    xyz = cloud.xyz.copy()
    quats = cloud.quats_wxyz.copy()
    scales = cloud.scales.copy()
    if rotation_deg is not None:
        r = rotation_matrix_xyz(rotation_deg)
        xyz = xyz @ r.T
        qg = matrix_to_quat_wxyz(r)
        quats = quat_multiply_wxyz(np.broadcast_to(qg, quats.shape), quats).astype(np.float32)
        quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8)
    if scale != 1.0:
        xyz *= float(scale)
        scales *= abs(float(scale))
    if translate is not None:
        xyz += np.asarray(translate, dtype=np.float32)[None, :]
    return GaussianCloud(xyz.astype(np.float32), cloud.rgb, cloud.opacity, scales.astype(np.float32), quats.astype(np.float32), cloud.source_ids, cloud.source_count)


def inverse_transform_points(points: np.ndarray, rotation_deg: list[float] | None, scale: float, translate: list[float] | None) -> np.ndarray:
    out = np.asarray(points, dtype=np.float32).copy()
    if translate is not None:
        out -= np.asarray(translate, dtype=np.float32)[None, :]
    if scale != 1.0:
        out /= float(scale)
    if rotation_deg is not None:
        out = out @ rotation_matrix_xyz(rotation_deg)
    return out


def transform_direction_to_local(direction_world: np.ndarray, rotation_deg: list[float] | None) -> np.ndarray:
    d = np.asarray(direction_world, dtype=np.float32)
    if rotation_deg is not None:
        d = d @ rotation_matrix_xyz(rotation_deg)
    return d / max(float(np.linalg.norm(d)), 1e-8)


def parse_vec3(text: str | None) -> list[float] | None:
    if text is None:
        return None
    values = [float(v.strip()) for v in text.split(",")]
    if len(values) != 3:
        raise ValueError("Expected three comma-separated numbers")
    return values


def write_labeled_ply(path: str | Path, xyz: np.ndarray, source_ids: np.ndarray, semantic: np.ndarray, organ_ids: np.ndarray) -> None:
    palette = np.array([[120, 120, 120], [55, 185, 65], [220, 65, 55], [235, 175, 40], [220, 80, 190], [80, 145, 230]], dtype=np.uint8)
    sem_valid = np.clip(semantic[source_ids], 0, len(palette) - 1)
    colors = palette[sem_valid]
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("semantic", "u1"), ("organ_id", "i4"), ("source_id", "i4")]
    arr = np.empty((xyz.shape[0],), dtype=dtype)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["red"], arr["green"], arr["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    arr["semantic"] = sem_valid.astype(np.uint8)
    arr["organ_id"] = organ_ids[source_ids].astype(np.int32)
    arr["source_id"] = source_ids.astype(np.int32)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(path))
