#!/usr/bin/env python3
"""Generate unlabeled organ-part proposals with SAM 2.1 Automatic Mask Generator.

This script does not ask an open-vocabulary model for "leaf", "stem"
or "branch". It first constrains SAM2 to the rendered plant foreground, rejects
whole-plant masks, splits disconnected components and saves local part proposals.
Semantic organ labels are inferred later in 3D by fuse_organs.py.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

try:
    import cv2
except Exception as exc:  # pragma: no cover
    raise SystemExit("Missing OpenCV: pip install opencv-python-headless") from exc


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plant Motion GS: SAM2 automatic part proposals")
    p.add_argument("--views", required=True, help="directory produced by render_views.py")
    p.add_argument("--out", required=True)
    p.add_argument("--model-id", default="facebook/sam2.1-hiera-base-plus")
    p.add_argument("--device", default="auto")
    p.add_argument("--points-per-side", type=int, default=64)
    p.add_argument("--points-per-batch", type=int, default=64)
    p.add_argument("--pred-iou-thresh", type=float, default=0.68)
    p.add_argument("--stability-score-thresh", type=float, default=0.84)
    p.add_argument("--stability-score-offset", type=float, default=0.7)
    p.add_argument("--crop-n-layers", type=int, default=1)
    p.add_argument("--crop-n-points-downscale-factor", type=int, default=2)
    p.add_argument("--min-mask-region-area", type=int, default=64)
    p.add_argument("--foreground-padding", type=int, default=32)
    p.add_argument("--foreground-dilate", type=int, default=3)
    p.add_argument("--min-foreground-precision", type=float, default=0.78)
    p.add_argument("--min-foreground-ratio", type=float, default=0.0015)
    p.add_argument("--max-foreground-ratio", type=float, default=0.42,
                   help="reject masks covering more than this fraction of the whole plant")
    p.add_argument("--min-area-px", type=int, default=80)
    p.add_argument("--max-masks-per-view", type=int, default=220)
    p.add_argument("--mask-nms-iou", type=float, default=0.90)
    p.add_argument("--split-components", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--suppress-covering-masks", action=argparse.BooleanOptionalAction, default=True,
                   help="drop large masks that merely cover several stronger local part proposals")
    p.add_argument("--enhance", choices=["none", "contrast", "plant"], default="plant")
    p.add_argument("--variants", default="rgb,enhanced",
                   help="comma separated: rgb,enhanced; using both costs about 2x")
    p.add_argument("--limit", type=int, default=0, help="process only the first N views for testing")
    return p.parse_args()


def bbox_from_mask(mask: np.ndarray, padding: int) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return (
        max(0, x0 - padding),
        max(0, y0 - padding),
        min(mask.shape[1], x1 + padding),
        min(mask.shape[0], y1 + padding),
    )


def enhance_image(image: np.ndarray, foreground: np.ndarray, mode: str) -> np.ndarray:
    out = image.copy()
    if mode == "none":
        return out
    # Keep a neutral background. SAM sees a coherent object rather than black void.
    out[~foreground] = np.array([180, 183, 183], dtype=np.uint8)
    lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clip = 2.0 if mode == "contrast" else 2.7
    grid = (8, 8) if mode == "contrast" else (6, 6)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid).apply(l)
    lab = cv2.merge([l, a, b])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if mode == "plant":
        # Mild edge-preserving denoise and unsharp mask reduce the synthetic-dot look.
        smooth = cv2.bilateralFilter(out, d=5, sigmaColor=28, sigmaSpace=5)
        blur = cv2.GaussianBlur(smooth, (0, 0), 1.0)
        out = cv2.addWeighted(smooth, 1.35, blur, -0.35, 0)
    out[~foreground] = np.array([180, 183, 183], dtype=np.uint8)
    return out


def split_components(mask: np.ndarray, min_area: int) -> list[np.ndarray]:
    labels, count = ndimage.label(mask)
    result: list[np.ndarray] = []
    if count == 0:
        return result
    areas = np.bincount(labels.ravel())
    for label_id in range(1, count + 1):
        if areas[label_id] >= min_area:
            result.append(labels == label_id)
    return result


def mask_bbox(mask: np.ndarray) -> list[int]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return [0, 0, 0, 0]
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return [x0, y0, x1 - x0, y1 - y0]


def shape_metrics(mask: np.ndarray) -> dict[str, float]:
    ys, xs = np.nonzero(mask)
    if xs.size < 3:
        return {"elongation": 1.0, "compactness": 0.0, "fillRatio": 0.0}
    coords = np.stack([xs, ys], axis=1).astype(np.float64)
    cov = np.cov(coords.T)
    vals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    elongation = math.sqrt(max(vals[0], 1e-8) / max(vals[1], 1e-8))
    bbox = mask_bbox(mask)
    fill_ratio = float(mask.sum()) / max(float(bbox[2] * bbox[3]), 1.0)
    eroded = ndimage.binary_erosion(mask)
    perimeter = float(np.count_nonzero(mask & ~eroded))
    compactness = float(4.0 * math.pi * mask.sum() / max(perimeter * perimeter, 1.0))
    return {"elongation": elongation, "compactness": compactness, "fillRatio": fill_ratio}


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(a | b))
    return inter / max(union, 1)


def nms_masks(records: list[dict[str, Any]], iou_threshold: float, max_count: int) -> list[dict[str, Any]]:
    records = sorted(records, key=lambda r: float(r["score"]), reverse=True)
    kept: list[dict[str, Any]] = []
    for record in records:
        mask = record["mask"]
        duplicate = False
        for existing in kept:
            if mask_iou(mask, existing["mask"]) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(record)
            if len(kept) >= max_count:
                break
    return kept




def suppress_covering_masks(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove whole-canopy masks that contain several stronger local masks.

    Plain IoU NMS does not remove a large plant mask because its IoU with each
    small leaf mask is low. This containment test handles that failure mode.
    """
    if len(records) < 4:
        return records
    ranked = sorted(records, key=lambda r: float(r["score"]), reverse=True)[:700]
    keep = np.ones(len(ranked), dtype=bool)
    for i, large in enumerate(ranked):
        if float(large["foregroundRatio"]) < 0.11:
            continue
        larea = int(large["area"]); lx, ly, lw, lh = large["bbox"]
        contained = 0; covered_area = 0
        checked = 0
        for j, small in enumerate(ranked):
            if i == j or not keep[j]:
                continue
            sarea = int(small["area"])
            if sarea >= larea * 0.62 or sarea < larea * 0.025:
                continue
            sx, sy, sw, sh = small["bbox"]
            cx, cy = sx + sw * 0.5, sy + sh * 0.5
            if not (lx <= cx <= lx + lw and ly <= cy <= ly + lh):
                continue
            checked += 1
            inter = int(np.count_nonzero(large["mask"] & small["mask"]))
            if inter / max(sarea, 1) >= 0.88 and float(small["score"]) >= float(large["score"]) * 0.72:
                contained += 1; covered_area += sarea
            if contained >= 4 and covered_area >= larea * 0.48:
                keep[i] = False
                break
            if checked >= 80:
                break
    return [record for record, ok in zip(ranked, keep) if ok]

def create_overlay(image: np.ndarray, records: list[dict[str, Any]]) -> Image.Image:
    base = Image.fromarray(image, mode="RGB").convert("RGBA")
    rng = np.random.default_rng(20260618)
    overlay = np.zeros((*image.shape[:2], 4), dtype=np.uint8)
    for i, record in enumerate(records):
        color = rng.integers(40, 235, size=3, dtype=np.uint8)
        mask = record["mask"]
        overlay[mask, :3] = color
        overlay[mask, 3] = 90
    result = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA"))
    draw = ImageDraw.Draw(result)
    for i, record in enumerate(records):
        x, y, w, h = record["bbox"]
        draw.rectangle([x, y, x + w, y + h], outline=(255, 255, 255, 155), width=1)
        draw.text((x + 2, y + 1), str(i), fill=(255, 255, 255, 220))
    return result


def build_generator(args: argparse.Namespace):
    try:
        import torch
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    except Exception as exc:
        raise SystemExit(
            "SAM2 is not installed. Install PyTorch for your CUDA setup, then run:\n"
            "  pip install git+https://github.com/facebookresearch/sam2.git huggingface_hub\n"
            f"Original import error: {exc}"
        ) from exc

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("Warning: SAM2 automatic mask generation on CPU is very slow.")

    generator = SAM2AutomaticMaskGenerator.from_pretrained(
        args.model_id,
        device=device,
        points_per_side=args.points_per_side,
        points_per_batch=args.points_per_batch,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        stability_score_offset=args.stability_score_offset,
        crop_n_layers=args.crop_n_layers,
        crop_n_points_downscale_factor=args.crop_n_points_downscale_factor,
        min_mask_region_area=args.min_mask_region_area,
        output_mode="binary_mask",
        use_m2m=True,
    )
    return generator, device


def main() -> None:
    args = parse_args()
    views = Path(args.views)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    image_paths = sorted((views / "images").glob("view_*.png"))
    if args.limit > 0:
        image_paths = image_paths[: args.limit]
    if not image_paths:
        raise SystemExit(f"No view_*.png files found under {views / 'images'}")

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for variant in variants:
        if variant not in {"rgb", "enhanced"}:
            raise SystemExit("--variants accepts rgb and/or enhanced")

    generator, device = build_generator(args)
    global_summary: dict[str, Any] = {
        "schemaVersion": "1.0.0",
        "modelId": args.model_id,
        "device": device,
        "settings": vars(args),
        "views": [],
    }

    for number, image_path in enumerate(image_paths, start=1):
        view_id = image_path.stem
        print(f"[{number}/{len(image_paths)}] SAM2 proposals for {view_id}", flush=True)
        image = np.array(Image.open(image_path).convert("RGB"))
        fg_path = views / "foreground" / f"{view_id}.png"
        if fg_path.exists():
            foreground = np.array(Image.open(fg_path).convert("L")) > 127
        else:
            foreground = np.ones(image.shape[:2], dtype=bool)
        if args.foreground_dilate > 0:
            foreground_allowed = ndimage.binary_dilation(foreground, iterations=args.foreground_dilate)
        else:
            foreground_allowed = foreground
        plant_area = max(int(foreground.sum()), 1)
        x0, y0, x1, y1 = bbox_from_mask(foreground, args.foreground_padding)
        crop_fg = foreground[y0:y1, x0:x1]

        candidates: list[dict[str, Any]] = []
        for variant in variants:
            source = image if variant == "rgb" else enhance_image(image, foreground_allowed, args.enhance)
            crop = source[y0:y1, x0:x1]
            annotations = generator.generate(crop)
            for ann in annotations:
                local_mask = np.asarray(ann["segmentation"], dtype=bool)
                components = split_components(local_mask, args.min_area_px) if args.split_components else [local_mask]
                for component in components:
                    full = np.zeros(image.shape[:2], dtype=bool)
                    full[y0:y1, x0:x1] = component
                    full &= foreground_allowed
                    area = int(full.sum())
                    if area < args.min_area_px:
                        continue
                    intersection = int(np.count_nonzero(full & foreground))
                    precision = intersection / max(area, 1)
                    foreground_ratio = intersection / plant_area
                    if precision < args.min_foreground_precision:
                        continue
                    if foreground_ratio < args.min_foreground_ratio or foreground_ratio > args.max_foreground_ratio:
                        continue
                    predicted_iou = float(ann.get("predicted_iou", 0.0))
                    stability = float(ann.get("stability_score", 0.0))
                    metrics = shape_metrics(full)
                    # Slight preference for high-quality masks that are not whole-plant sized.
                    size_prior = math.exp(-max(0.0, foreground_ratio - 0.18) * 2.5)
                    score = predicted_iou * stability * precision * size_prior
                    candidates.append({
                        "mask": full,
                        "score": float(score),
                        "predictedIou": predicted_iou,
                        "stabilityScore": stability,
                        "foregroundPrecision": float(precision),
                        "foregroundRatio": float(foreground_ratio),
                        "area": area,
                        "bbox": mask_bbox(full),
                        "variant": variant,
                        **metrics,
                    })

        if args.suppress_covering_masks:
            candidates = suppress_covering_masks(candidates)
        kept = nms_masks(candidates, args.mask_nms_iou, args.max_masks_per_view)
        view_dir = out / view_id / "proposals"
        view_dir.mkdir(parents=True, exist_ok=True)
        metadata: list[dict[str, Any]] = []
        for i, record in enumerate(kept):
            mask_path = view_dir / f"mask_{i:04d}.png"
            Image.fromarray(record["mask"].astype(np.uint8) * 255, mode="L").save(mask_path)
            metadata.append({k: v for k, v in record.items() if k != "mask"})
        with open(out / view_id / "proposals.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        create_overlay(image, kept).save(out / view_id / "overlay.png")
        Image.fromarray(enhance_image(image, foreground_allowed, args.enhance), mode="RGB").save(out / view_id / "sam_input.png")
        global_summary["views"].append({
            "viewId": view_id,
            "rawCandidates": len(candidates),
            "keptProposals": len(kept),
            "plantPixels": plant_area,
        })
        print(f"  kept {len(kept)} of {len(candidates)} filtered candidates")

    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(global_summary, f, indent=2)
    print(f"Wrote SAM2 proposals to {out}")


if __name__ == "__main__":
    main()
