#!/usr/bin/env python3
"""Render AI-friendly multiview images from a 3DGS PLY.

Preferred backend: gsplat (real Gaussian rasterization on CUDA).
Fallback backend: a dense surfel renderer that fills only within the projected
plant silhouette, producing less point-cloud-like inputs for AI segmentation.

Outputs include RGB, alpha/foreground, depth and a dominant Gaussian-ID map.
The ID map is used later to lift SAM2 proposals back to the original PLY IDs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from scipy import ndimage

from ply_gaussians import GaussianCloud, apply_transform, load_gaussian_ply, parse_vec3


def normalize(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-8)


def look_at_cv(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """World-to-camera matrix using OpenCV axes: x right, y down, z forward."""
    forward = normalize(target - eye)
    right = normalize(np.cross(forward, up))
    if float(np.linalg.norm(right)) < 1e-7:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    down = normalize(np.cross(forward, right))
    r = np.stack([right, down, forward], axis=0).astype(np.float32)
    t = -(r @ eye.astype(np.float32))
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = r
    view[:3, 3] = t
    return view


def make_orbit_cameras(
    xyz: np.ndarray,
    up_axis: str,
    views_per_elevation: int,
    elevations: list[float],
    distance_scale: float,
    fov_deg: float,
    width: int,
    height: int,
) -> list[dict]:
    mn, mx = xyz.min(axis=0), xyz.max(axis=0)
    center = (mn + mx) * 0.5
    extent = mx - mn
    diag = float(np.linalg.norm(extent))
    radius = max(diag * distance_scale, 1e-3)
    up = np.array([0, 1, 0], dtype=np.float32) if up_axis == "y" else np.array([0, 0, 1], dtype=np.float32)
    focal = 0.5 * min(width, height) / math.tan(math.radians(fov_deg) * 0.5)
    k = np.array([[focal, 0, width * 0.5], [0, focal, height * 0.5], [0, 0, 1]], dtype=np.float32)

    cams: list[dict] = []
    for elevation in elevations:
        er = math.radians(elevation)
        for i in range(views_per_elevation):
            az = 2.0 * math.pi * i / views_per_elevation
            if up_axis == "y":
                offset = np.array([
                    math.cos(er) * math.cos(az),
                    math.sin(er),
                    math.cos(er) * math.sin(az),
                ], dtype=np.float32)
            else:
                offset = np.array([
                    math.cos(er) * math.cos(az),
                    math.cos(er) * math.sin(az),
                    math.sin(er),
                ], dtype=np.float32)
            eye = center + radius * offset
            view = look_at_cv(eye, center, up)
            cams.append({
                "eye": eye.tolist(),
                "target": center.tolist(),
                "up": up.tolist(),
                "viewMatrix": view.tolist(),
                "K": k.tolist(),
                "azimuthDeg": math.degrees(az),
                "elevationDeg": float(elevation),
                "near": max(diag * 0.002, 1e-4),
                "far": max(diag * 8.0, 1.0),
            })
    return cams


def project_points(xyz: np.ndarray, view: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cam = xyz @ view[:3, :3].T + view[:3, 3][None, :]
    z = cam[:, 2]
    x = k[0, 0] * cam[:, 0] / np.maximum(z, 1e-8) + k[0, 2]
    y = k[1, 1] * cam[:, 1] / np.maximum(z, 1e-8) + k[1, 2]
    valid = z > 1e-6
    return x, y, z, valid


def disk_offsets(radius: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    keep = xx * xx + yy * yy <= radius * radius
    return xx[keep].astype(np.int32), yy[keep].astype(np.int32)


def zbuffer_disks(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    ids: np.ndarray,
    radii: np.ndarray,
    width: int,
    height: int,
    *,
    chunk_size: int = 100_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize integer-radius disks into dominant-ID and depth maps."""
    index_map = np.full((height, width), -1, dtype=np.int64)
    depth = np.full((height, width), np.inf, dtype=np.float32)
    xi_all = np.rint(x).astype(np.int32)
    yi_all = np.rint(y).astype(np.int32)
    radii = np.asarray(radii, dtype=np.int32)

    for radius in sorted(set(int(v) for v in np.unique(radii))):
        select = np.nonzero(radii == radius)[0]
        if select.size == 0:
            continue
        ox, oy = disk_offsets(max(0, radius))
        count_offsets = len(ox)
        for start in range(0, select.size, chunk_size):
            idx = select[start:start + chunk_size]
            xx = (xi_all[idx, None] + ox[None, :]).reshape(-1)
            yy = (yi_all[idx, None] + oy[None, :]).reshape(-1)
            zz = np.repeat(z[idx], count_offsets)
            ii = np.repeat(ids[idx], count_offsets)
            inside = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
            if not np.any(inside):
                continue
            xx, yy, zz, ii = xx[inside], yy[inside], zz[inside], ii[inside]
            flat = yy.astype(np.int64) * width + xx.astype(np.int64)
            order = np.lexsort((zz, flat))
            flat_sorted = flat[order]
            _, first = np.unique(flat_sorted, return_index=True)
            chosen = order[first]
            pix = flat[chosen]
            cand_z = zz[chosen]
            cand_id = ii[chosen]
            current = depth.reshape(-1)[pix]
            nearer = cand_z < current
            if np.any(nearer):
                pix2 = pix[nearer]
                depth.reshape(-1)[pix2] = cand_z[nearer]
                index_map.reshape(-1)[pix2] = cand_id[nearer]
    return index_map, depth


def fill_index_gaps(index_map: np.ndarray, foreground: np.ndarray, max_distance: float) -> np.ndarray:
    valid = index_map >= 0
    if not np.any(valid):
        return index_map
    distance, nearest = ndimage.distance_transform_edt(~valid, return_indices=True)
    filled = index_map.copy()
    use = foreground & (~valid) & (distance <= float(max_distance))
    filled[use] = index_map[nearest[0][use], nearest[1][use]]
    return filled


def clean_foreground(alpha: np.ndarray, threshold: float, close_px: int, min_component_ratio: float) -> np.ndarray:
    fg = alpha >= float(threshold)
    if close_px > 0:
        structure = ndimage.generate_binary_structure(2, 2)
        fg = ndimage.binary_closing(fg, structure=structure, iterations=close_px)
        fg = ndimage.binary_fill_holes(fg)
    labels, count = ndimage.label(fg)
    if count > 0:
        areas = np.bincount(labels.ravel())
        largest = max(int(areas[1:].max()), 1)
        keep = np.nonzero(areas >= largest * float(min_component_ratio))[0]
        keep = keep[keep != 0]
        fg = np.isin(labels, keep)
    return fg.astype(bool)


def composite(rgb: np.ndarray, alpha: np.ndarray, background: np.ndarray) -> np.ndarray:
    a = np.clip(alpha[..., None], 0.0, 1.0)
    return np.clip(rgb * a + background[None, None, :] * (1.0 - a), 0.0, 1.0)


def depth_visualization(depth: np.ndarray, foreground: np.ndarray) -> np.ndarray:
    out = np.zeros_like(depth, dtype=np.float32)
    vals = depth[foreground & np.isfinite(depth)]
    if vals.size:
        lo, hi = np.percentile(vals, [2, 98])
        if hi <= lo:
            hi = lo + 1e-5
        out[foreground] = 1.0 - np.clip((depth[foreground] - lo) / (hi - lo), 0.0, 1.0)
    return (out * 255.0).astype(np.uint8)


def render_with_gsplat(
    cloud: GaussianCloud,
    camera: dict,
    width: int,
    height: int,
    background: np.ndarray,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch
    from gsplat.rendering import rasterization

    means = torch.from_numpy(cloud.xyz).to(device=device, dtype=torch.float32)
    quats = torch.from_numpy(cloud.quats_wxyz).to(device=device, dtype=torch.float32)
    scales = torch.from_numpy(cloud.scales).to(device=device, dtype=torch.float32)
    opacities = torch.from_numpy(cloud.opacity).to(device=device, dtype=torch.float32)
    colors = torch.from_numpy(cloud.rgb).to(device=device, dtype=torch.float32)
    view = torch.tensor(camera["viewMatrix"], device=device, dtype=torch.float32)[None, ...]
    k = torch.tensor(camera["K"], device=device, dtype=torch.float32)[None, ...]
    backgrounds = torch.tensor(background, device=device, dtype=torch.float32)[None, ...]

    with torch.inference_mode():
        rendered, alphas, _ = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=view,
            Ks=k,
            width=width,
            height=height,
            near_plane=float(camera["near"]),
            far_plane=float(camera["far"]),
            radius_clip=0.0,
            eps2d=0.3,
            sh_degree=None,
            packed=True,
            backgrounds=backgrounds,
            render_mode="RGB+ED",
            rasterize_mode="antialiased",
        )
    arr = rendered[0].detach().float().cpu().numpy()
    rgb_composited = np.clip(arr[..., :3], 0.0, 1.0)
    depth = arr[..., 3] if arr.shape[-1] > 3 else np.full((height, width), np.inf, dtype=np.float32)
    alpha = np.clip(alphas[0, ..., 0].detach().float().cpu().numpy(), 0.0, 1.0)
    # gsplat RGB already includes the background. Recover foreground RGB where possible.
    denom = np.maximum(alpha[..., None], 1e-5)
    rgb_fg = np.clip((rgb_composited - background[None, None, :] * (1.0 - alpha[..., None])) / denom, 0.0, 1.0)
    return rgb_fg.astype(np.float32), alpha.astype(np.float32), depth.astype(np.float32)


def render_with_surfel(
    cloud: GaussianCloud,
    camera: dict,
    width: int,
    height: int,
    background: np.ndarray,
    radius: int,
    close_px: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    view = np.asarray(camera["viewMatrix"], dtype=np.float32)
    k = np.asarray(camera["K"], dtype=np.float32)
    x, y, z, valid = project_points(cloud.xyz, view, k)
    valid &= (x >= -radius) & (x < width + radius) & (y >= -radius) & (y < height + radius)
    ids = cloud.source_ids[valid]
    rows = np.nonzero(valid)[0]
    rr = np.full((rows.size,), int(radius), dtype=np.int32)
    index_map, depth = zbuffer_disks(x[valid], y[valid], z[valid], ids, rr, width, height)
    occupied = index_map >= 0
    fg = ndimage.binary_closing(occupied, iterations=max(1, close_px))
    fg = ndimage.binary_fill_holes(fg)
    # Keep a bounded dilation so nearby splats form leaf surfaces without flooding gaps.
    fg = ndimage.binary_dilation(fg, iterations=1)
    distance, nearest = ndimage.distance_transform_edt(~occupied, return_indices=True)
    nearest_ids = index_map[nearest[0], nearest[1]]
    fg &= distance <= max(3.0, radius * 2.5)
    index_map = np.where(fg, nearest_ids, -1)

    id_to_row = cloud.id_to_row()
    rows_for_pixels = np.full_like(index_map, -1, dtype=np.int64)
    valid_ids = index_map >= 0
    rows_for_pixels[valid_ids] = id_to_row[index_map[valid_ids]]
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    rgb[valid_ids] = cloud.rgb[rows_for_pixels[valid_ids]]
    # Mild normalized blur removes the hard disk appearance while preserving gaps.
    maskf = fg.astype(np.float32)
    sigma = max(0.6, radius * 0.45)
    weight = ndimage.gaussian_filter(maskf, sigma=sigma)
    for c in range(3):
        num = ndimage.gaussian_filter(rgb[..., c] * maskf, sigma=sigma)
        rgb[..., c] = np.divide(num, np.maximum(weight, 1e-5), out=np.zeros_like(num), where=weight > 1e-5)
    alpha = np.clip(ndimage.gaussian_filter(maskf, sigma=max(0.5, radius * 0.25)), 0.0, 1.0)
    depth_filled = depth.copy()
    finite = np.isfinite(depth)
    if np.any(finite):
        depth_filled[fg & ~finite] = depth[nearest[0][fg & ~finite], nearest[1][fg & ~finite]]
    return rgb, alpha, depth_filled, index_map


def choose_background(name: str) -> np.ndarray:
    if name == "white":
        return np.array([1.0, 1.0, 1.0], dtype=np.float32)
    if name == "black":
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)
    if name == "warm-gray":
        return np.array([0.78, 0.77, 0.73], dtype=np.float32)
    return np.array([0.70, 0.72, 0.72], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plant Motion GS: render AI-friendly multiview images from a 3DGS PLY")
    p.add_argument("--ply", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--renderer", choices=["auto", "gsplat", "surfel"], default="auto")
    p.add_argument("--device", default="auto", help="auto, cuda, cuda:0, or cpu; gsplat requires CUDA")
    p.add_argument("--up", choices=["y", "z"], default="y")
    p.add_argument("--image-size", type=int, default=1024)
    p.add_argument("--views", type=int, default=12, help="views per elevation")
    p.add_argument("--elevations", default="-10,15,35")
    p.add_argument("--fov-deg", type=float, default=42.0)
    p.add_argument("--distance-scale", type=float, default=1.35)
    p.add_argument("--background", choices=["white", "gray", "warm-gray", "black"], default="gray")
    p.add_argument("--min-opacity", type=float, default=0.02)
    p.add_argument("--scale-mode", choices=["auto", "log", "linear"], default="auto")
    p.add_argument("--opacity-mode", choices=["auto", "logit", "linear"], default="auto")
    p.add_argument("--surfel-radius", type=int, default=3)
    p.add_argument("--index-radius-scale", type=float, default=2.2)
    p.add_argument("--index-min-radius", type=int, default=1)
    p.add_argument("--index-max-radius", type=int, default=7)
    p.add_argument("--index-fill-distance", type=float, default=6.0)
    p.add_argument("--foreground-alpha", type=float, default=0.025)
    p.add_argument("--foreground-close", type=int, default=1)
    p.add_argument("--min-component-ratio", type=float, default=0.01)
    p.add_argument("--rotate-deg", default=None, help="XYZ degrees, e.g. 180,0,0")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--translate", default=None, help="XYZ translation")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    for name in ["images", "alpha", "foreground", "depth", "depth_vis", "index_maps", "meta"]:
        (out / name).mkdir(parents=True, exist_ok=True)

    rotation = parse_vec3(args.rotate_deg)
    translate = parse_vec3(args.translate)
    original = load_gaussian_ply(
        args.ply,
        scale_mode=args.scale_mode,
        opacity_mode=args.opacity_mode,
        min_opacity=args.min_opacity,
    )
    cloud = apply_transform(original, rotation, float(args.scale), translate)
    if cloud.xyz.size == 0:
        raise SystemExit("No valid Gaussians remained after filtering")

    elevations = [float(v.strip()) for v in args.elevations.split(",") if v.strip()]
    width = height = int(args.image_size)
    cameras = make_orbit_cameras(cloud.xyz, args.up, args.views, elevations, args.distance_scale, args.fov_deg, width, height)
    background = choose_background(args.background)

    selected_renderer = args.renderer
    device = args.device
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    if selected_renderer == "auto":
        if device.startswith("cuda"):
            try:
                import gsplat  # noqa: F401
                selected_renderer = "gsplat"
            except Exception:
                selected_renderer = "surfel"
        else:
            selected_renderer = "surfel"
    if selected_renderer == "gsplat" and not device.startswith("cuda"):
        raise SystemExit("gsplat rendering requires a CUDA device; use --renderer surfel for CPU fallback")

    manifest = {
        "schemaVersion": "1.0.0",
        "ply": str(Path(args.ply).resolve()),
        "sourceCount": int(original.source_count),
        "validCount": int(cloud.xyz.shape[0]),
        "width": width,
        "height": height,
        "upAxis": args.up,
        "renderer": selected_renderer,
        "background": args.background,
        "fovDeg": float(args.fov_deg),
        "transform": {"rotationDeg": rotation, "scale": float(args.scale), "translate": translate},
        "boundsTransformed": {"min": cloud.xyz.min(axis=0).tolist(), "max": cloud.xyz.max(axis=0).tolist()},
        "cameras": [],
    }

    for index, camera in enumerate(cameras):
        view_id = f"view_{index:03d}"
        print(f"[{index + 1}/{len(cameras)}] {view_id} using {selected_renderer}", flush=True)
        try:
            if selected_renderer == "gsplat":
                rgb, alpha, depth = render_with_gsplat(cloud, camera, width, height, background, device)
                view = np.asarray(camera["viewMatrix"], dtype=np.float32)
                k = np.asarray(camera["K"], dtype=np.float32)
                x, y, z, valid = project_points(cloud.xyz, view, k)
                valid &= (x >= -args.index_max_radius) & (x < width + args.index_max_radius) & (y >= -args.index_max_radius) & (y < height + args.index_max_radius)
                focal = float(k[0, 0])
                radii = np.ceil(focal * np.max(cloud.scales[valid], axis=1) / np.maximum(z[valid], 1e-6) * args.index_radius_scale)
                radii = np.clip(radii, args.index_min_radius, args.index_max_radius).astype(np.int32)
                index_map, index_depth = zbuffer_disks(x[valid], y[valid], z[valid], cloud.source_ids[valid], radii, width, height)
            else:
                rgb, alpha, depth, index_map = render_with_surfel(
                    cloud, camera, width, height, background, args.surfel_radius, args.foreground_close
                )
                index_depth = depth
        except Exception as exc:
            if args.renderer == "auto" and selected_renderer == "gsplat":
                print(f"gsplat failed for {view_id}: {exc}\nFalling back to surfel renderer.", file=sys.stderr)
                selected_renderer = "surfel"
                manifest["renderer"] = "surfel"
                rgb, alpha, depth, index_map = render_with_surfel(
                    cloud, camera, width, height, background, args.surfel_radius, args.foreground_close
                )
                index_depth = depth
            else:
                raise

        foreground = clean_foreground(alpha, args.foreground_alpha, args.foreground_close, args.min_component_ratio)
        index_map = fill_index_gaps(index_map, foreground, args.index_fill_distance)
        index_map[~foreground] = -1
        rgb_composited = composite(rgb, alpha * foreground.astype(np.float32), background)

        Image.fromarray((rgb_composited * 255.0).astype(np.uint8), mode="RGB").save(out / "images" / f"{view_id}.png")
        Image.fromarray((np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").save(out / "alpha" / f"{view_id}.png")
        Image.fromarray((foreground.astype(np.uint8) * 255), mode="L").save(out / "foreground" / f"{view_id}.png")
        Image.fromarray(depth_visualization(depth, foreground), mode="L").save(out / "depth_vis" / f"{view_id}.png")
        np.save(out / "depth" / f"{view_id}.npy", depth.astype(np.float32))
        np.save(out / "index_maps" / f"{view_id}.index.npy", index_map.astype(np.int32))

        visible_ids = np.unique(index_map[index_map >= 0])
        meta = {
            "viewId": view_id,
            "camera": camera,
            "foregroundPixels": int(foreground.sum()),
            "visibleGaussianIds": int(visible_ids.size),
            "renderer": selected_renderer,
        }
        with open(out / "meta" / f"{view_id}.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        manifest["cameras"].append({"viewId": view_id, **camera})

    with open(out / "views.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {len(cameras)} views to {out}")
    print(f"Renderer: {manifest['renderer']}; valid Gaussians: {cloud.xyz.shape[0]:,}/{original.source_count:,}")


if __name__ == "__main__":
    main()
