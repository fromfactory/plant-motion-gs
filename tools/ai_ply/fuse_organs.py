#!/usr/bin/env python3
"""Fuse SAM2 part proposals into a plant organ graph and per-splat bindings.

This pipeline deliberately separates *proposal generation* from *semantic interpretation*:
SAM2 proposes coherent 2D parts; this script merges them across views, estimates a
continuous main stem, attaches branch connectors, and classifies leaf-like 3D parts.
No text prompt or newly-trained plant model is required.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

from ply_gaussians import (
    GaussianCloud,
    apply_transform,
    inverse_transform_points,
    load_gaussian_ply,
    matrix_to_quat_wxyz,
    parse_vec3,
    rotation_matrix_xyz,
    transform_direction_to_local,
    write_labeled_ply,
)

LABELS = np.array(["unknown", "leaf", "stem", "branch", "flower", "fruit"])
UNKNOWN, LEAF, STEM, BRANCH = 0, 1, 2, 3


@dataclass
class Proposal:
    view_id: str
    path: Path
    source_ids: np.ndarray
    rows: np.ndarray
    score: float
    center: np.ndarray
    radius: float
    voxel_codes: np.ndarray
    metrics: dict[str, float]


@dataclass
class FusedPart:
    source_ids: np.ndarray
    rows: np.ndarray
    score: float
    views: int
    center: np.ndarray
    metrics: dict[str, float]


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n, dtype=np.int32)
        self.rank = np.zeros(n, dtype=np.uint8)

    def find(self, x: int) -> int:
        p = int(self.parent[x])
        while p != int(self.parent[p]):
            self.parent[p] = self.parent[int(self.parent[p])]
            p = int(self.parent[p])
        while x != p:
            nx = int(self.parent[x])
            self.parent[x] = p
            x = nx
        return p

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plant Motion GS: fuse SAM2 proposals into plant organs")
    p.add_argument("--ply", required=True)
    p.add_argument("--views", required=True)
    p.add_argument("--proposals", required=True)
    p.add_argument("--out-asset", required=True)
    p.add_argument("--out-bindings", required=True)
    p.add_argument("--out-labeled-ply", default=None)
    p.add_argument("--out-report", default=None)
    p.add_argument("--splats-uri", default="./plant.ply")
    p.add_argument("--name", default="plant-motion-gs-plant")
    p.add_argument("--up", choices=["y", "z"], default=None)
    p.add_argument("--min-proposal-points", type=int, default=80)
    p.add_argument("--merge-containment", type=float, default=0.24)
    p.add_argument("--merge-point-containment", type=float, default=0.10)
    p.add_argument("--merge-max-size-ratio", type=float, default=3.0,
                   help="prevents a large multi-leaf mask from bridging several small masks")
    p.add_argument("--merge-neighbors", type=int, default=28)
    p.add_argument("--merge-distance-ratio", type=float, default=0.24)
    p.add_argument("--signature-resolution", type=int, default=120)
    p.add_argument("--stem-segments", type=int, default=14)
    p.add_argument("--centerline-bins", type=int, default=64)
    p.add_argument("--stem-radius-ratio", type=float, default=0.0,
                   help="0=auto; otherwise fraction of plant diagonal")
    p.add_argument("--leaf-min-points", type=int, default=180)
    p.add_argument("--leaf-min-planarity", type=float, default=0.06)
    p.add_argument("--leaf-max-linearity", type=float, default=0.985)
    p.add_argument("--leaf-nms-containment", type=float, default=0.62)
    p.add_argument("--max-leaves", type=int, default=72)
    p.add_argument("--rotate-deg", default=None, help="override views.json transform")
    p.add_argument("--scale", type=float, default=None, help="override views.json transform")
    p.add_argument("--translate", default=None, help="override views.json transform")
    return p.parse_args()


def up_index(up: str) -> int:
    return 1 if up == "y" else 2


def lateral_indices(up: str) -> tuple[int, int]:
    return (0, 2) if up == "y" else (0, 1)


def pca_metrics(points: np.ndarray) -> dict[str, float]:
    if points.shape[0] < 4:
        return {"linearity": 1.0, "planarity": 0.0, "scattering": 0.0, "extent": 0.0, "flatness": 0.0}
    centered = points - np.mean(points, axis=0, keepdims=True)
    cov = np.cov(centered.T)
    vals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-12))[::-1]
    l1, l2, l3 = [float(v) for v in vals]
    return {
        "linearity": (l1 - l2) / l1,
        "planarity": (l2 - l3) / l1,
        "scattering": l3 / l1,
        "flatness": 1.0 - min(1.0, math.sqrt(l3 / max(l2, 1e-12))),
        "extent": float(np.linalg.norm(np.percentile(points, 98, axis=0) - np.percentile(points, 2, axis=0))),
    }


def oriented_frame(points: np.ndarray, preferred_axis: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center0 = np.mean(points, axis=0)
    centered = points - center0[None, :]
    vals, vecs = np.linalg.eigh(np.cov(centered.T))
    vecs = vecs[:, np.argsort(vals)[::-1]]
    if preferred_axis is not None:
        preferred = preferred_axis / max(float(np.linalg.norm(preferred_axis)), 1e-8)
        if float(np.dot(vecs[:, 0], preferred)) < 0:
            vecs[:, 0] *= -1
    if np.linalg.det(vecs) < 0:
        vecs[:, -1] *= -1
    local = centered @ vecs
    lo = np.percentile(local, 1, axis=0)
    hi = np.percentile(local, 99, axis=0)
    center = center0 + vecs @ ((lo + hi) * 0.5)
    half_size = np.maximum((hi - lo) * 0.55, 1e-5)
    return center.astype(np.float32), half_size.astype(np.float32), vecs.astype(np.float32)


def quat_xyzw_from_matrix(r: np.ndarray) -> list[float]:
    q = matrix_to_quat_wxyz(r)
    return [float(q[1]), float(q[2]), float(q[3]), float(q[0])]


def frame_align_y(axis: np.ndarray) -> np.ndarray:
    y = axis / max(float(np.linalg.norm(axis)), 1e-8)
    helper = np.array([0, 0, 1], dtype=np.float32)
    if abs(float(np.dot(y, helper))) > 0.9:
        helper = np.array([1, 0, 0], dtype=np.float32)
    x = np.cross(y, helper)
    x /= max(float(np.linalg.norm(x)), 1e-8)
    z = np.cross(x, y)
    z /= max(float(np.linalg.norm(z)), 1e-8)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def encode_voxels(points: np.ndarray, origin: np.ndarray, voxel_size: float, dims: np.ndarray) -> np.ndarray:
    ijk = np.floor((points - origin[None, :]) / voxel_size).astype(np.int64)
    ijk = np.clip(ijk, 0, dims[None, :] - 1)
    codes = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    return np.unique(codes)


def load_proposals(
    proposals_root: Path,
    views_root: Path,
    cloud: GaussianCloud,
    transformed_xyz: np.ndarray,
    min_points: int,
    signature_resolution: int,
) -> list[Proposal]:
    id_to_row = cloud.id_to_row()
    mn, mx = transformed_xyz.min(axis=0), transformed_xyz.max(axis=0)
    diag = max(float(np.linalg.norm(mx - mn)), 1e-6)
    voxel_size = diag / max(signature_resolution, 16)
    dims = np.maximum(np.ceil((mx - mn) / voxel_size).astype(np.int64) + 3, 4)
    proposals: list[Proposal] = []

    for view_dir in sorted(proposals_root.glob("view_*")):
        if not view_dir.is_dir():
            continue
        view_id = view_dir.name
        index_path = views_root / "index_maps" / f"{view_id}.index.npy"
        if not index_path.exists():
            continue
        index_map = np.load(index_path)
        metadata_path = view_dir / "proposals.json"
        metadata = []
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for mask_path in sorted((view_dir / "proposals").glob("mask_*.png")):
            match = re.search(r"(\d+)$", mask_path.stem)
            idx = int(match.group(1)) if match else -1
            meta = metadata[idx] if 0 <= idx < len(metadata) else {}
            mask = np.asarray(Image.open(mask_path).convert("L")) > 127
            if mask.shape != index_map.shape:
                mask = np.asarray(Image.open(mask_path).convert("L").resize((index_map.shape[1], index_map.shape[0]), Image.Resampling.NEAREST)) > 127
            source_ids = np.unique(index_map[mask])
            source_ids = source_ids[source_ids >= 0].astype(np.int64)
            if source_ids.size == 0:
                continue
            rows = id_to_row[source_ids]
            keep = rows >= 0
            source_ids, rows = source_ids[keep], rows[keep]
            if rows.size < min_points:
                continue
            pts = transformed_xyz[rows]
            center = np.median(pts, axis=0).astype(np.float32)
            radius = float(np.percentile(np.linalg.norm(pts - center[None, :], axis=1), 95))
            codes = encode_voxels(pts, mn, voxel_size, dims)
            metrics = pca_metrics(pts)
            score = float(meta.get("score", 0.5))
            proposals.append(Proposal(view_id, mask_path, source_ids, rows, score, center, radius, codes, metrics))
    return proposals


def containment_sorted(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.intersect1d(a, b, assume_unique=True).size
    return inter / max(min(a.size, b.size), 1)


def fuse_proposals(
    proposals: list[Proposal],
    xyz: np.ndarray,
    merge_containment: float,
    merge_point_containment: float,
    merge_neighbors: int,
    merge_distance: float,
    merge_max_size_ratio: float,
) -> list[FusedPart]:
    if not proposals:
        return []
    centers = np.stack([p.center for p in proposals], axis=0)
    tree = cKDTree(centers)
    k = min(max(2, merge_neighbors + 1), len(proposals))
    _, neighbors = tree.query(centers, k=k)
    if neighbors.ndim == 1:
        neighbors = neighbors[:, None]
    uf = UnionFind(len(proposals))
    for i, row in enumerate(neighbors):
        for j_raw in row[1:]:
            j = int(j_raw)
            if j <= i or proposals[i].view_id == proposals[j].view_id:
                continue
            center_distance = float(np.linalg.norm(proposals[i].center - proposals[j].center))
            allowed = max(merge_distance, (proposals[i].radius + proposals[j].radius) * 0.8)
            if center_distance > allowed:
                continue
            vi = proposals[i].voxel_codes
            vj = proposals[j].voxel_codes
            vinter = np.intersect1d(vi, vj, assume_unique=True).size
            voxel_overlap = vinter / max(min(vi.size, vj.size), 1)
            voxel_iou = vinter / max(vi.size + vj.size - vinter, 1)
            size_ratio = max(vi.size, vj.size) / max(min(vi.size, vj.size), 1)
            # A large group mask must not act as a bridge between separate leaves.
            if voxel_iou >= merge_containment * 0.55 or (
                voxel_overlap >= merge_containment and size_ratio <= merge_max_size_ratio
            ):
                uf.union(i, j)
                continue
            pi = proposals[i].source_ids
            pj = proposals[j].source_ids
            pinter = np.intersect1d(pi, pj, assume_unique=True).size
            point_overlap = pinter / max(min(pi.size, pj.size), 1)
            point_iou = pinter / max(pi.size + pj.size - pinter, 1)
            point_size_ratio = max(pi.size, pj.size) / max(min(pi.size, pj.size), 1)
            if point_iou >= merge_point_containment or (
                point_overlap >= merge_point_containment * 1.8 and point_size_ratio <= merge_max_size_ratio
            ):
                uf.union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(len(proposals)):
        groups.setdefault(uf.find(i), []).append(i)

    parts: list[FusedPart] = []
    for members in groups.values():
        ids = np.unique(np.concatenate([proposals[i].source_ids for i in members]))
        rows = np.unique(np.concatenate([proposals[i].rows for i in members]))
        pts = xyz[rows]
        score = float(np.mean([proposals[i].score for i in members]))
        views = len({proposals[i].view_id for i in members})
        metrics = pca_metrics(pts)
        parts.append(FusedPart(ids, rows, score, views, np.mean(pts, axis=0).astype(np.float32), metrics))
    return sorted(parts, key=lambda p: (p.views, p.score, p.rows.size), reverse=True)


def preliminary_leaf_parts(parts: list[FusedPart], min_points: int, min_planarity: float, max_linearity: float) -> list[FusedPart]:
    result = []
    for part in parts:
        m = part.metrics
        if part.rows.size < min_points:
            continue
        broad_enough = m["planarity"] >= min_planarity or m["flatness"] >= 0.42
        not_pure_line = m["linearity"] <= max_linearity
        if broad_enough and not_pure_line:
            result.append(part)
    return result


def estimate_centerline(
    xyz: np.ndarray,
    excluded_rows: np.ndarray,
    up: str,
    bins: int,
) -> np.ndarray:
    ui = up_index(up)
    li = lateral_indices(up)
    n = xyz.shape[0]
    allowed = np.ones(n, dtype=bool)
    allowed[excluded_rows] = False
    pts = xyz[allowed]
    if pts.shape[0] < 100:
        pts = xyz

    umin, umax = np.percentile(xyz[:, ui], [1, 99])
    height = max(float(umax - umin), 1e-6)
    diag = max(float(np.linalg.norm(np.ptp(xyz, axis=0))), 1e-6)
    root_slice = pts[pts[:, ui] <= umin + height * 0.08]
    if root_slice.shape[0] < 20:
        root_slice = pts[np.argsort(pts[:, ui])[: max(20, pts.shape[0] // 20)]]
    previous = np.median(root_slice[:, li], axis=0)
    search_radius = diag * 0.075
    path = []

    edges = np.linspace(umin, umax, bins + 1)
    for bi in range(bins):
        a, b = edges[bi], edges[bi + 1]
        slice_pts = pts[(pts[:, ui] >= a) & (pts[:, ui] <= b)]
        center = np.zeros(3, dtype=np.float32)
        center[ui] = (a + b) * 0.5
        if slice_pts.shape[0] > 0:
            dist = np.linalg.norm(slice_pts[:, li] - previous[None, :], axis=1)
            near = slice_pts[dist <= search_radius]
            if near.shape[0] < 12:
                order = np.argsort(dist)
                near = slice_pts[order[: min(max(12, slice_pts.shape[0] // 8), slice_pts.shape[0])]]
            if near.shape[0] > 0:
                lateral = np.median(near[:, li], axis=0)
                # Low-pass tracking prevents jumps into a side leaf/branch.
                previous = previous * 0.45 + lateral * 0.55
        center[list(li)] = previous
        path.append(center)

    path = np.stack(path, axis=0)
    if path.shape[0] >= 9:
        window = min(11, path.shape[0] if path.shape[0] % 2 == 1 else path.shape[0] - 1)
        for axis in range(3):
            if axis != ui:
                path[:, axis] = savgol_filter(path[:, axis], window_length=window, polyorder=2, mode="interp")
    return path.astype(np.float32)


def resample_polyline(path: np.ndarray, count: int) -> np.ndarray:
    if path.shape[0] <= 1:
        return np.repeat(path[:1], count, axis=0)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cumulative[-1])
    if total < 1e-8:
        return np.repeat(path[:1], count, axis=0)
    targets = np.linspace(0.0, total, count)
    result = np.empty((count, 3), dtype=np.float32)
    for d in range(3):
        result[:, d] = np.interp(targets, cumulative, path[:, d])
    return result


def nearest_polyline(xyz: np.ndarray, path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(path)
    distance, index = tree.query(xyz, k=1)
    return distance.astype(np.float32), index.astype(np.int32)


def estimate_stem_radius(xyz: np.ndarray, path: np.ndarray, up: str, override_ratio: float) -> float:
    diag = max(float(np.linalg.norm(np.ptp(xyz, axis=0))), 1e-6)
    if override_ratio > 0:
        return diag * override_ratio
    distance, path_index = nearest_polyline(xyz, path)
    radii = []
    for i in range(path.shape[0]):
        local = distance[path_index == i]
        if local.size >= 20:
            radii.append(float(np.percentile(local, 12)))
    base = float(np.median(radii)) if radii else float(np.percentile(distance, 3))
    return float(np.clip(base * 2.15, diag * 0.006, diag * 0.036))


def leaf_part_nms(parts: list[FusedPart], containment_threshold: float, max_count: int) -> list[FusedPart]:
    ranked = sorted(parts, key=lambda p: (p.views * p.score, p.rows.size), reverse=True)
    kept: list[FusedPart] = []
    for part in ranked:
        duplicate = False
        for old in kept:
            if containment_sorted(part.source_ids, old.source_ids) >= containment_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(part)
            if len(kept) >= max_count:
                break
    return kept


def point_segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ab = b - a
    denom = max(float(np.dot(ab, ab)), 1e-10)
    t = np.clip(((points - a[None, :]) @ ab) / denom, 0.0, 1.0)
    closest = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(points - closest, axis=1), t


def world_frame_to_local(frame_world: np.ndarray, rotation_deg: list[float] | None) -> np.ndarray:
    if rotation_deg is None:
        return frame_world
    rg = rotation_matrix_xyz(rotation_deg)
    return rg.T @ frame_world


def bounds_to_local(
    center_world: np.ndarray,
    size_world: np.ndarray,
    frame_world: np.ndarray,
    rotation_deg: list[float] | None,
    scale: float,
    translate: list[float] | None,
) -> tuple[list[float], list[float], list[float]]:
    center_local = inverse_transform_points(center_world[None, :], rotation_deg, scale, translate)[0]
    frame_local = world_frame_to_local(frame_world, rotation_deg)
    size_local = size_world / max(abs(scale), 1e-8)
    return center_local.tolist(), size_local.tolist(), quat_xyzw_from_matrix(frame_local)


def make_asset_and_bindings(
    original: GaussianCloud,
    xyz_world: np.ndarray,
    path_world: np.ndarray,
    stem_radius: float,
    leaf_parts: list[FusedPart],
    up: str,
    stem_segments: int,
    rotation: list[float] | None,
    scale: float,
    translate: list[float] | None,
    splats_uri: str,
    name: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    source_count = original.source_count
    semantic = np.zeros(source_count, dtype=np.uint8)
    organ_ids = np.full(source_count, -1, dtype=np.int32)
    local = np.zeros((source_count, 3), dtype=np.float32)
    stiffness = np.ones(source_count, dtype=np.float32)
    phase = np.zeros(source_count, dtype=np.float32)
    confidence = np.zeros(source_count, dtype=np.float32)

    path = resample_polyline(path_world, stem_segments + 1)
    path_distance, path_nearest = nearest_polyline(xyz_world, path)
    stem_rows = np.nonzero(path_distance <= stem_radius)[0]
    height_world = max(float(np.ptp(xyz_world[:, up_index(up)])), 1e-6)
    height_local = height_world / max(abs(scale), 1e-8)
    organs: list[dict[str, Any]] = []
    stem_organ_ids: list[int] = []

    for i in range(stem_segments):
        a, b = path[i], path[i + 1]
        axis = b - a
        length = max(float(np.linalg.norm(axis)), 1e-6)
        frame = frame_align_y(axis)
        center = (a + b) * 0.5
        size = np.array([stem_radius * 1.35, length * 0.58, stem_radius * 1.35], dtype=np.float32)
        center_local, size_local, quat_local = bounds_to_local(center, size, frame, rotation, scale, translate)
        s = (i + 0.5) / stem_segments
        organ_id = len(organs)
        stem_organ_ids.append(organ_id)
        organs.append({
            "id": organ_id,
            "parentId": stem_organ_ids[i - 1] if i > 0 else None,
            "kind": "stem",
            "name": f"stem_{i:02d}",
            "bounds": {"type": "ellipsoid", "center": center_local, "size": size_local, "rotation": quat_local, "softness": max(size_local) * 0.12},
            "plant": {"axisS": s, "stiffness": 1.25 - 0.45 * s},
            "motion": {
                "amplitude": height_local * (0.0008 + 0.0055 * s * s),
                "frequency": 0.72,
                "phase": i * 0.27,
                "stiffness": 1.25 - 0.45 * s,
                "direction": transform_direction_to_local(np.array([1.0, 0.02 if up == "y" else 0.14, 0.14 if up == "y" else 0.02]), rotation).tolist(),
                "tipGain": s,
                "turbulence": 0.02,
                "wiltDrop": 0.0,
            },
            "metadata": {"source": "continuous-centerline", "inheritMotion": 0.985},
        })

    # Assign stem points to nearest segment.
    source_ids_stem = original.source_ids[stem_rows]
    seg_index = np.clip(path_nearest[stem_rows] - 1, 0, stem_segments - 1)
    for row, source_id, si in zip(stem_rows, source_ids_stem, seg_index):
        semantic[source_id] = STEM
        organ_ids[source_id] = stem_organ_ids[int(si)]
        global_s = float(path_nearest[row]) / max(stem_segments, 1)
        local[source_id] = [global_s, float(path_distance[row] / max(stem_radius, 1e-8)), 0.0]
        stiffness[source_id] = 1.25 - 0.45 * global_s
        phase[source_id] = global_s * 1.7
        confidence[source_id] = 0.78

    leaf_records = []
    assigned_leaf_sets: list[np.ndarray] = []
    for leaf_index, part in enumerate(leaf_parts):
        rows_all = part.rows[path_distance[part.rows] > stem_radius * 1.05]
        if rows_all.size < 30:
            continue
        pts_all = xyz_world[rows_all]

        # Root = point nearest the continuous stem; tip = farthest from that root.
        local_dist, nearest_idx = nearest_polyline(pts_all, path)
        root_local_idx = int(np.argmin(local_dist))
        root = pts_all[root_local_idx]
        tip = pts_all[int(np.argmax(np.linalg.norm(pts_all - root[None, :], axis=1)))]
        u_axis = tip - root
        if float(np.linalg.norm(u_axis)) < 1e-6:
            _, _, pca_frame0 = oriented_frame(pts_all)
            u_axis = pca_frame0[:, 0]
        u_axis /= max(float(np.linalg.norm(u_axis)), 1e-8)

        # Estimate a transverse direction, then locate where a narrow petiole/branch
        # widens into the lamina. This produces a branch even when a SAM proposal
        # contains both petiole and leaf blade.
        _, _, pca_frame0 = oriented_frame(pts_all, u_axis)
        normal0 = pca_frame0[:, 2]
        v_axis0 = np.cross(normal0, u_axis)
        if float(np.linalg.norm(v_axis0)) < 1e-6:
            v_axis0 = pca_frame0[:, 1]
        v_axis0 /= max(float(np.linalg.norm(v_axis0)), 1e-8)
        rel0 = pts_all - root[None, :]
        u_raw0 = rel0 @ u_axis
        v_raw0 = rel0 @ v_axis0
        u_lo0, u_hi0 = np.percentile(u_raw0, [1, 99])
        u_span0 = max(float(u_hi0 - u_lo0), 1e-8)
        widths: list[float] = []
        counts: list[int] = []
        bin_count = 12
        edges = np.linspace(u_lo0, u_hi0, bin_count + 1)
        for bi in range(bin_count):
            in_bin = (u_raw0 >= edges[bi]) & (u_raw0 <= edges[bi + 1])
            vv = v_raw0[in_bin]
            counts.append(int(vv.size))
            widths.append(float(np.percentile(np.abs(vv - np.median(vv)), 90)) if vv.size >= 6 else 0.0)
        max_width = max(widths) if widths else 0.0
        width_threshold = max(stem_radius * 1.15, max_width * 0.24)
        lamina_bin = 0
        for bi, (width, count) in enumerate(zip(widths, counts)):
            if bi >= 1 and count >= 8 and width >= width_threshold:
                lamina_bin = bi
                break
        lamina_start = float(edges[lamina_bin])
        lamina_mask = u_raw0 >= lamina_start - u_span0 * 0.03
        if int(np.count_nonzero(lamina_mask)) < 30:
            lamina_mask = np.ones_like(u_raw0, dtype=bool)
            lamina_start = float(u_lo0)

        leaf_rows = rows_all[lamina_mask]
        leaf_pts = xyz_world[leaf_rows]
        lamina_root = root + u_axis * max(lamina_start, 0.0)

        center, size, pca_frame = oriented_frame(leaf_pts, u_axis)
        normal = pca_frame[:, 2]
        v_axis = np.cross(normal, u_axis)
        if float(np.linalg.norm(v_axis)) < 1e-6:
            v_axis = pca_frame[:, 1]
        v_axis /= max(float(np.linalg.norm(v_axis)), 1e-8)
        normal = np.cross(u_axis, v_axis)
        normal /= max(float(np.linalg.norm(normal)), 1e-8)
        leaf_frame = np.stack([v_axis, u_axis, normal], axis=1).astype(np.float32)
        rel = leaf_pts - lamina_root[None, :]
        u_raw = rel @ u_axis
        u_min, u_max = np.percentile(u_raw, [1, 99])
        u = np.clip((u_raw - u_min) / max(float(u_max - u_min), 1e-8), 0.0, 1.0)
        v_raw = rel @ v_axis
        v_scale = max(float(np.percentile(np.abs(v_raw), 98)), 1e-8)
        n_raw = rel @ normal
        n_scale = max(float(np.percentile(np.abs(n_raw), 98)), 1e-8)

        anchor_idx = int(nearest_idx[root_local_idx])
        anchor = path[anchor_idx]
        parent_stem = stem_organ_ids[min(max(anchor_idx - 1, 0), stem_segments - 1)]
        branch_vector = lamina_root - anchor
        branch_length = float(np.linalg.norm(branch_vector))
        branch_organ_id: int | None = None
        if branch_length > stem_radius * 1.15:
            frame = frame_align_y(branch_vector)
            branch_size = np.array([stem_radius * 0.72, branch_length * 0.58, stem_radius * 0.72], dtype=np.float32)
            branch_center = (anchor + lamina_root) * 0.5
            c_local, s_local, q_local = bounds_to_local(branch_center, branch_size, frame, rotation, scale, translate)
            branch_organ_id = len(organs)
            organs.append({
                "id": branch_organ_id,
                "parentId": parent_stem,
                "kind": "branch",
                "name": f"branch_{leaf_index:03d}",
                "bounds": {"type": "ellipsoid", "center": c_local, "size": s_local, "rotation": q_local, "softness": max(s_local) * 0.10},
                "plant": {"axisS": 0.65, "stiffness": 0.92},
                "motion": {
                    "amplitude": height_local * 0.0042,
                    "frequency": 0.95,
                    "phase": (leaf_index * 1.37) % (2 * math.pi),
                    "stiffness": 0.92,
                    "direction": transform_direction_to_local(np.array([1.0, 0.02 if up == "y" else 0.16, 0.16 if up == "y" else 0.02]), rotation).tolist(),
                    "tipGain": 0.72,
                    "turbulence": 0.08,
                    "wiltDrop": height_local * 0.0055,
                },
                "metadata": {"source": "inferred-petiole-or-branch", "inheritMotion": 0.992},
            })
            d_branch, t_branch = point_segment_distance(xyz_world, anchor, lamina_root)
            branch_rows = np.nonzero((d_branch <= stem_radius * 0.95) & (semantic[original.source_ids] == UNKNOWN))[0]
            # Also include the narrow root-side portion of this proposal.
            proposal_branch_rows = rows_all[~lamina_mask]
            branch_rows = np.unique(np.concatenate([branch_rows, proposal_branch_rows]))
            _, branch_t_all = point_segment_distance(xyz_world[branch_rows], anchor, lamina_root)
            branch_d_all, _ = point_segment_distance(xyz_world[branch_rows], anchor, lamina_root)
            for row, tval, dval in zip(branch_rows, branch_t_all, branch_d_all):
                source_id = int(original.source_ids[row])
                if semantic[source_id] == STEM and dval <= stem_radius:
                    continue
                semantic[source_id] = BRANCH
                organ_ids[source_id] = branch_organ_id
                local[source_id] = [float(tval), float(dval / max(stem_radius * 0.95, 1e-8)), 0.0]
                stiffness[source_id] = 0.95 - 0.25 * float(tval)
                phase[source_id] = float((leaf_index * 1.37) % (2 * math.pi))
                confidence[source_id] = max(confidence[source_id], 0.62)

        center_local, size_local, quat_local = bounds_to_local(center, size, leaf_frame, rotation, scale, translate)
        leaf_organ_id = len(organs)
        parent = branch_organ_id if branch_organ_id is not None else parent_stem
        leaf_height = float((center[up_index(up)] - xyz_world[:, up_index(up)].min()) / height_world)
        organs.append({
            "id": leaf_organ_id,
            "parentId": parent,
            "kind": "leaf",
            "name": f"leaf_{leaf_index:03d}",
            "bounds": {"type": "ellipsoid", "center": center_local, "size": [max(float(v), 1e-5) for v in size_local], "rotation": quat_local, "softness": max(size_local) * 0.08},
            "plant": {"leafU": 0.74, "leafV": 0.5, "stiffness": 0.82},
            "motion": {
                "amplitude": height_local * (0.0045 + 0.0065 * max(0.0, leaf_height)),
                "frequency": 1.12 + 0.035 * (leaf_index % 9),
                "phase": (leaf_index * 1.61803398875) % (2 * math.pi),
                "stiffness": 0.82,
                "direction": transform_direction_to_local(np.array([1.0, 0.025 if up == "y" else 0.22, 0.22 if up == "y" else 0.025]), rotation).tolist(),
                "tipGain": 0.9,
                "turbulence": 0.22,
                "wiltDrop": height_local * 0.022,
            },
            "metadata": {"source": "sam2-proposal-3d-fusion", "proposalViews": part.views, "proposalScore": part.score, "inheritMotion": 1.0},
        })

        part_conf = float(np.clip(0.42 + 0.08 * part.views + 0.35 * part.score, 0.0, 0.98))
        source_ids = original.source_ids[leaf_rows]
        for source_id, uu, vv, nn in zip(source_ids, u, v_raw / v_scale, n_raw / n_scale):
            if part_conf >= confidence[source_id] or semantic[source_id] == UNKNOWN:
                semantic[source_id] = LEAF
                organ_ids[source_id] = leaf_organ_id
                local[source_id] = [float(uu), float(np.clip(vv, -1, 1)), float(np.clip(nn, -1, 1))]
                stiffness[source_id] = 1.0 - 0.55 * float(uu)
                phase[source_id] = float((leaf_index * 1.61803398875 + uu * 0.7) % (2 * math.pi))
                confidence[source_id] = part_conf
        assigned_leaf_sets.append(source_ids)
        leaf_records.append({
            "organId": leaf_organ_id,
            "sourcePoints": int(leaf_rows.size),
            "views": int(part.views),
            "score": float(part.score),
            "rootWorld": lamina_root.tolist(),
            "tipWorld": tip.tolist(),
            "petioleLengthWorld": branch_length,
        })

    transform: dict[str, Any] = {}
    if rotation is not None:
        transform["rotationDeg"] = rotation
    if scale != 1.0:
        transform["scale"] = scale
    if translate is not None:
        transform["position"] = translate
    source: dict[str, Any] = {"splatsUri": splats_uri, "format": "ply"}
    if transform:
        source["transform"] = transform

    original_bounds = {"min": original.xyz.min(axis=0).tolist(), "max": original.xyz.max(axis=0).tolist()}
    asset = {
        "version": "1.0.0",
        "name": name,
        "source": source,
        "units": "unknown",
        "upAxis": up,
        "bounds": original_bounds,
        "organs": organs,
        "presets": {
            "wind": {
                "direction": transform_direction_to_local(np.array([1.0, 0.0 if up == "y" else 0.18, 0.18 if up == "y" else 0.0]), rotation).tolist(),
                "strength": 1.0,
                "gust": 0.38,
                "frequency": 1.0,
                "turbulence": 0.24,
            },
            "hydration": {"defaultValue": 1.0, "wiltStrength": 1.0},
            "growth": {"defaultValue": 1.0},
        },
        "render": {"backend": "spark", "lod": True, "lodScale": 1.0, "debugRegions": True},
        "metadata": {
            "bindingsUri": Path("plant.bindings.npz").name,
            "segmentation": {
                "method": "sam2-automatic-proposals-plus-3d-plant-refinement",
                "stemRadiusWorld": stem_radius,
                "stemSegments": stem_segments,
                "leafOrgans": len(leaf_records),
                "coordinateFix": "Organ bounds are inverse-transformed to PLY-local coordinates.",
            },
        },
    }
    bindings = {
        "semantic": semantic,
        "organ_ids": organ_ids,
        "local": local,
        "stiffness": stiffness,
        "phase": phase,
        "confidence": confidence,
        "labels": LABELS,
    }
    report = {
        "sourceCount": int(source_count),
        "assigned": int(np.count_nonzero(organ_ids >= 0)),
        "semanticCounts": {str(LABELS[i]): int(np.count_nonzero(semantic == i)) for i in range(len(LABELS))},
        "organs": {"stem": len(stem_organ_ids), "branch": sum(o["kind"] == "branch" for o in organs), "leaf": len(leaf_records)},
        "stemRadiusWorld": stem_radius,
        "stemPathWorld": path.tolist(),
        "leaves": leaf_records,
    }
    return asset, bindings, report


def main() -> None:
    args = parse_args()
    views_root = Path(args.views)
    proposals_root = Path(args.proposals)
    view_manifest = json.loads((views_root / "views.json").read_text(encoding="utf-8"))
    transform = view_manifest.get("transform", {})
    rotation = parse_vec3(args.rotate_deg) if args.rotate_deg is not None else transform.get("rotationDeg")
    scale = float(args.scale) if args.scale is not None else float(transform.get("scale", 1.0) or 1.0)
    translate = parse_vec3(args.translate) if args.translate is not None else transform.get("translate")
    up = args.up or view_manifest.get("upAxis", "y")

    original = load_gaussian_ply(args.ply, min_opacity=0.0)
    transformed = apply_transform(original, rotation, scale, translate)
    xyz = transformed.xyz
    diag = max(float(np.linalg.norm(np.ptp(xyz, axis=0))), 1e-6)

    proposals = load_proposals(
        proposals_root,
        views_root,
        original,
        xyz,
        args.min_proposal_points,
        args.signature_resolution,
    )
    if not proposals:
        raise SystemExit("No usable SAM2 proposals were found. Inspect proposals/*/overlay.png and thresholds.")
    print(f"Loaded {len(proposals)} usable 2D proposals")

    parts = fuse_proposals(
        proposals,
        xyz,
        args.merge_containment,
        args.merge_point_containment,
        args.merge_neighbors,
        diag * args.merge_distance_ratio,
        args.merge_max_size_ratio,
    )
    print(f"Fused into {len(parts)} multiview 3D parts")

    preliminary = preliminary_leaf_parts(parts, args.leaf_min_points, args.leaf_min_planarity, args.leaf_max_linearity)
    excluded_rows = np.unique(np.concatenate([p.rows for p in preliminary])) if preliminary else np.empty((0,), dtype=np.int64)
    centerline = estimate_centerline(xyz, excluded_rows, up, args.centerline_bins)
    stem_radius = estimate_stem_radius(xyz, centerline, up, args.stem_radius_ratio)
    distance_to_stem, _ = nearest_polyline(xyz, centerline)

    # Final leaf test: retain non-linear/planar parts away from the continuous stem.
    final_leaf_parts: list[FusedPart] = []
    for part in preliminary:
        away_fraction = float(np.mean(distance_to_stem[part.rows] > stem_radius * 1.15))
        if away_fraction < 0.35:
            continue
        final_leaf_parts.append(part)
    final_leaf_parts = leaf_part_nms(final_leaf_parts, args.leaf_nms_containment, args.max_leaves)
    print(f"Selected {len(final_leaf_parts)} leaf-like 3D parts; stem radius={stem_radius:.6g}")

    asset, bindings, report = make_asset_and_bindings(
        original,
        xyz,
        centerline,
        stem_radius,
        final_leaf_parts,
        up,
        args.stem_segments,
        rotation,
        scale,
        translate,
        args.splats_uri,
        args.name,
    )

    asset["metadata"]["bindingsUri"] = Path(args.out_bindings).name

    out_asset = Path(args.out_asset)
    out_asset.parent.mkdir(parents=True, exist_ok=True)
    out_asset.write_text(json.dumps(asset, indent=2), encoding="utf-8")
    out_bindings = Path(args.out_bindings)
    out_bindings.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_bindings, **bindings)

    if args.out_labeled_ply:
        write_labeled_ply(args.out_labeled_ply, original.xyz, original.source_ids, bindings["semantic"], bindings["organ_ids"])
    report_path = Path(args.out_report) if args.out_report else out_asset.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote {out_asset}")
    print(f"Wrote {out_bindings}")
    if args.out_labeled_ply:
        print(f"Wrote {args.out_labeled_ply}")
    print(f"Organs: {report['organs']}; assigned splats: {report['assigned']:,}/{report['sourceCount']:,}")


if __name__ == "__main__":
    main()
