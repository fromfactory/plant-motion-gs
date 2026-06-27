#!/usr/bin/env python3
"""One-command PLY -> SAM2 proposals -> 3D organs -> browser runtime asset."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run render -> SAM2 proposals -> 3D fusion -> runtime preparation")
    p.add_argument("--ply", required=True)
    p.add_argument("--asset-dir", default="apps/viewer/public/assets")
    p.add_argument("--work-dir", default="work/plant_ai")
    p.add_argument("--splats-uri", default="./plant.ply")
    p.add_argument("--up", choices=["y", "z"], default="y")
    p.add_argument("--rotate-deg", default=None)
    p.add_argument("--renderer", choices=["auto", "gsplat", "surfel"], default="auto")
    p.add_argument("--image-size", type=int, default=1024)
    p.add_argument("--views", type=int, default=12)
    p.add_argument("--elevations", default="-10,15,35")
    p.add_argument("--model-id", default="facebook/sam2.1-hiera-base-plus")
    p.add_argument("--stem-segments", type=int, default=16)
    p.add_argument("--max-leaves", type=int, default=72)
    p.add_argument("--skip-render", action="store_true")
    p.add_argument("--skip-sam", action="store_true")
    p.add_argument("--proposal-mode", choices=["balanced", "fine"], default="fine")
    p.add_argument("--leaf-min-points", type=int, default=180)
    p.add_argument("--unknown-fill-ratio", type=float, default=0.018)
    p.add_argument("--motion-hz", type=int, default=12)
    return p.parse_args()


def run(command: list[str]) -> None:
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    here = Path(__file__).resolve().parent
    work = Path(args.work_dir)
    views = work / "views"
    proposals = work / "proposals"
    fusion = work / "fusion"
    fusion.mkdir(parents=True, exist_ok=True)
    asset_dir = Path(args.asset_dir)
    asset_dir.mkdir(parents=True, exist_ok=True)

    transform_args: list[str] = ["--rotate-deg", args.rotate_deg] if args.rotate_deg else []

    if not args.skip_render:
        run([
            sys.executable, str(here / "render_views.py"),
            "--ply", args.ply, "--out", str(views), "--renderer", args.renderer,
            "--up", args.up, "--image-size", str(args.image_size), "--views", str(args.views),
            f"--elevations={args.elevations}", *transform_args,
        ])

    if not args.skip_sam:
        command = [
            sys.executable, str(here / "segment_views_sam2.py"),
            "--views", str(views), "--out", str(proposals), "--model-id", args.model_id,
        ]
        if args.proposal_mode == "fine":
            command += [
                "--max-foreground-ratio", "0.26",
                "--min-foreground-ratio", "0.0008",
                "--points-per-side", "72",
                "--max-masks-per-view", "240",
                "--mask-nms-iou", "0.90",
                "--suppress-covering-masks",
            ]
        run(command)

    fused_asset = fusion / "plant.asset.json"
    fused_npz = fusion / "plant.bindings.npz"
    fused_semantic = fusion / "plant.semantic.ply"
    fused_report = fusion / "plant.segmentation.report.json"
    run([
        sys.executable, str(here / "fuse_organs.py"),
        "--ply", args.ply, "--views", str(views), "--proposals", str(proposals),
        "--out-asset", str(fused_asset), "--out-bindings", str(fused_npz),
        "--out-labeled-ply", str(fused_semantic), "--out-report", str(fused_report),
        "--splats-uri", args.splats_uri, "--stem-segments", str(args.stem_segments),
        "--max-leaves", str(args.max_leaves),
        "--merge-containment", "0.52", "--merge-point-containment", "0.28",
        "--merge-distance-ratio", "0.10", "--merge-max-size-ratio", "1.45",
        "--leaf-nms-containment", "0.86", "--leaf-min-points", str(args.leaf_min_points),
        *transform_args,
    ])

    run([
        sys.executable, str(here / "prepare_runtime_asset.py"),
        "--source-ply", args.ply, "--base-asset", str(fused_asset), "--bindings", str(fused_npz),
        "--out-asset", str(asset_dir / "plant.asset.json"),
        "--out-bindings", str(asset_dir / "plant.bindings.npz"),
        "--out-bindings-bin", str(asset_dir / "plant.bindings.bin"),
        "--out-labeled-ply", str(asset_dir / "plant.semantic.ply"),
        "--out-report", str(asset_dir / "plant.segmentation.report.json"),
        "--unknown-fill-ratio", str(args.unknown_fill_ratio), "--motion-hz", str(args.motion_hz),
    ])

    print("\nPipeline complete")
    print(f"  views:          {views}")
    print(f"  proposals:      {proposals}")
    print(f"  final asset:    {asset_dir / 'plant.asset.json'}")
    print(f"  browser motion: {asset_dir / 'plant.bindings.bin'}")
    print("Start the viewer with: pnpm dev")


if __name__ == "__main__":
    main()
