#!/usr/bin/env python3
"""Prepare a fused plant asset for the browser runtime.

The SAM2/3D fusion output is expressed in a consistent transformed frame.
This step preserves those organ assignments, performs a small local hole fill,
tunes organ-specific motion, and writes a compact browser binary.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ply_gaussians import apply_transform, load_gaussian_ply, write_labeled_ply

UNKNOWN, LEAF, STEM, BRANCH = 0, 1, 2, 3
LABELS = np.array(["unknown", "leaf", "stem", "branch", "flower", "fruit"], dtype="U16")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preserve 3D fusion labels and prepare a browser motion asset")
    p.add_argument("--source-ply", required=True)
    p.add_argument("--base-asset", required=True)
    p.add_argument("--bindings", required=True)
    p.add_argument("--out-asset", required=True)
    p.add_argument("--out-bindings", required=True)
    p.add_argument("--out-bindings-bin", required=True)
    p.add_argument("--out-labeled-ply", default=None)
    p.add_argument("--out-report", default=None)
    p.add_argument("--unknown-fill-ratio", type=float, default=0.018,
                   help="fill only holes this close to an assigned splat, as a fraction of cloud diagonal")
    p.add_argument("--motion-hz", type=int, default=12)
    p.add_argument("--name", default=None)
    return p.parse_args()


def write_bindings_bin(path: str | Path, data: dict[str, np.ndarray]) -> None:
    count = int(len(data["organ_ids"]))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    organ = data["organ_ids"].astype(np.int32, copy=False)
    semantic = data["semantic"].astype(np.uint8, copy=False)
    local = data["local"].astype(np.float32, copy=False)
    stiffness = data["stiffness"].astype(np.float32, copy=False)
    phase = data["phase"].astype(np.float32, copy=False)
    confidence = data["confidence"].astype(np.float32, copy=False)
    with out.open("wb") as f:
        f.write(struct.pack("<4sIII", b"PMG1", count, 32, 0))
        record = struct.Struct("<iB3x3ffff")
        for i in range(count):
            f.write(record.pack(
                int(organ[i]), int(semantic[i]),
                float(local[i, 0]), float(local[i, 1]), float(local[i, 2]),
                float(stiffness[i]), float(phase[i]), float(confidence[i]),
            ))


def load_bindings(path: str | Path) -> dict[str, np.ndarray]:
    src = np.load(path)
    count = int(src["organ_ids"].shape[0])
    return {
        "semantic": np.asarray(src["semantic"], dtype=np.uint8).copy(),
        "organ_ids": np.asarray(src["organ_ids"], dtype=np.int32).copy(),
        "local": np.asarray(src["local"], dtype=np.float32).reshape(count, 3).copy(),
        "stiffness": np.asarray(src["stiffness"], dtype=np.float32).copy(),
        "phase": np.asarray(src["phase"], dtype=np.float32).copy(),
        "confidence": np.asarray(src["confidence"], dtype=np.float32).copy(),
        "labels": np.asarray(src["labels"] if "labels" in src.files else LABELS),
    }


def transformed_cloud(asset: dict[str, Any], source_ply: str) -> tuple[Any, Any]:
    cloud = load_gaussian_ply(source_ply)
    transform = asset.get("source", {}).get("transform", {}) or {}
    rotation = transform.get("rotationDeg")
    scale_raw = transform.get("scale", 1.0)
    scale = float(scale_raw) if isinstance(scale_raw, (int, float)) else 1.0
    translate = transform.get("position")
    return cloud, apply_transform(cloud, rotation, scale, translate)


def fill_local_holes(asset: dict[str, Any], source_ply: str, data: dict[str, np.ndarray], ratio: float) -> int:
    if ratio <= 0:
        return 0
    cloud, world = transformed_cloud(asset, source_ply)
    ids = cloud.source_ids
    assigned_rows = np.nonzero(data["organ_ids"][ids] >= 0)[0]
    unknown_rows = np.nonzero(data["organ_ids"][ids] < 0)[0]
    if assigned_rows.size == 0 or unknown_rows.size == 0:
        return 0
    diag = max(float(np.linalg.norm(np.ptp(world.xyz, axis=0))), 1e-8)
    tree = cKDTree(world.xyz[assigned_rows])
    distance, nearest = tree.query(world.xyz[unknown_rows], k=1, workers=-1)
    keep = distance <= diag * float(ratio)
    filled = 0
    for row, source_near in zip(unknown_rows[keep], assigned_rows[nearest[keep]]):
        sid = int(ids[row])
        near_sid = int(ids[source_near])
        data["semantic"][sid] = data["semantic"][near_sid]
        data["organ_ids"][sid] = data["organ_ids"][near_sid]
        data["local"][sid] = data["local"][near_sid]
        data["stiffness"][sid] = min(1.25, float(data["stiffness"][near_sid]) + 0.05)
        data["phase"][sid] = data["phase"][near_sid]
        data["confidence"][sid] = min(0.35, max(0.18, float(data["confidence"][near_sid]) * 0.45))
        filled += 1
    return filled


def tune_motion(asset: dict[str, Any], source_ply: str) -> None:
    cloud, world = transformed_cloud(asset, source_ply)
    up = asset.get("upAxis", "y")
    ui = 1 if up == "y" else 2
    height_world = max(float(np.ptp(world.xyz[:, ui])), 1e-6)
    transform = asset.get("source", {}).get("transform", {}) or {}
    scale_raw = transform.get("scale", 1.0)
    scale = abs(float(scale_raw)) if isinstance(scale_raw, (int, float)) else 1.0
    height = height_world / max(scale, 1e-8)

    organs = asset.get("organs", [])
    stem_organs = sorted((o for o in organs if o.get("kind") == "stem"), key=lambda o: float(o.get("plant", {}).get("axisS", 0.0)))
    for index, organ in enumerate(stem_organs):
        s = float(organ.get("plant", {}).get("axisS", (index + 0.5) / max(len(stem_organs), 1)))
        motion = organ.setdefault("motion", {})
        motion.update({
            "amplitude": height * (0.0012 + 0.0105 * s * s),
            "frequency": 0.66,
            "phase": 0.0,
            "stiffness": max(0.82, 1.34 - 0.45 * s),
            "tipGain": s,
            "turbulence": 0.025,
            "wiltDrop": 0.0,
        })
        organ.setdefault("metadata", {})["axisStart"] = max(0.0, index / max(len(stem_organs), 1))
        organ["metadata"]["axisEnd"] = min(1.0, (index + 1) / max(len(stem_organs), 1))
        if index > 0:
            organ["parentId"] = stem_organs[index - 1]["id"]

    for index, organ in enumerate(organs):
        kind = organ.get("kind")
        motion = organ.setdefault("motion", {})
        phase = float(motion.get("phase", index * 1.37)) % (2 * math.pi)
        if kind == "branch":
            motion.update({
                "amplitude": height * 0.010,
                "frequency": 0.82,
                "phase": phase,
                "stiffness": 0.96,
                "tipGain": 0.78,
                "turbulence": 0.08,
                "wiltDrop": height * 0.024,
            })
        elif kind == "leaf":
            motion.update({
                "amplitude": height * 0.027,
                "frequency": 1.10 + 0.025 * (index % 9),
                "phase": phase,
                "stiffness": 0.80,
                "tipGain": 0.94,
                "turbulence": 0.42,
                "wiltDrop": height * 0.060,
            })


def main() -> None:
    args = parse_args()
    base_path = Path(args.base_asset)
    asset = json.loads(base_path.read_text(encoding="utf-8"))
    data = load_bindings(args.bindings)
    if data["organ_ids"].shape[0] != load_gaussian_ply(args.source_ply).source_count:
        raise SystemExit("Binding count does not match the source PLY vertex count")

    filled = fill_local_holes(asset, args.source_ply, data, args.unknown_fill_ratio)
    tune_motion(asset, args.source_ply)
    if args.name:
        asset["name"] = args.name
    asset["version"] = "1.0.0"
    asset["bindings"] = {
        "uri": f"./{Path(args.out_bindings_bin).name}",
        "format": "bin",
        "fields": ["organId", "semantic", "local", "stiffness", "phase", "confidence"],
    }
    render = asset.setdefault("render", {})
    render.update({
        "backend": "spark",
        "lod": False,
        "lodScale": 1.0,
        "opacity": float(render.get("opacity", 1.0)),
        "debugRegions": True,
        "motionBackend": "cpu-bindings",
        "motionHz": max(2, int(args.motion_hz)),
    })
    metadata = asset.setdefault("metadata", {})
    metadata["runtimePreparation"] = {
        "method": "preserve-fusion-labels-plus-local-hole-fill",
        "unknownFillRatio": float(args.unknown_fill_ratio),
        "nearFilled": int(filled),
        "displayTransform": asset.get("source", {}).get("transform"),
    }

    out_asset = Path(args.out_asset)
    out_asset.parent.mkdir(parents=True, exist_ok=True)
    out_asset.write_text(json.dumps(asset, indent=2), encoding="utf-8")
    out_npz = Path(args.out_bindings)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **data)
    write_bindings_bin(args.out_bindings_bin, data)

    cloud = load_gaussian_ply(args.source_ply)
    if args.out_labeled_ply:
        write_labeled_ply(args.out_labeled_ply, cloud.xyz, cloud.source_ids, data["semantic"], data["organ_ids"])

    report = {
        "sourceCount": int(data["organ_ids"].shape[0]),
        "assigned": int(np.count_nonzero(data["organ_ids"] >= 0)),
        "unassigned": int(np.count_nonzero(data["organ_ids"] < 0)),
        "nearFilled": int(filled),
        "semanticCounts": {str(LABELS[i]): int(np.count_nonzero(data["semantic"] == i)) for i in range(len(LABELS))},
        "organs": {
            "stem": sum(o.get("kind") == "stem" for o in asset.get("organs", [])),
            "branch": sum(o.get("kind") == "branch" for o in asset.get("organs", [])),
            "leaf": sum(o.get("kind") == "leaf" for o in asset.get("organs", [])),
        },
        "transform": asset.get("source", {}).get("transform"),
        "method": "SAM2 proposals + 3D fusion preserved for runtime",
    }
    if args.out_report:
        Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_asset}")
    print(f"Wrote {out_npz}")
    print(f"Wrote {args.out_bindings_bin}")
    print(f"Assigned {report['assigned']:,}/{report['sourceCount']:,}; locally filled {filled:,}; transform={report['transform']}")


if __name__ == "__main__":
    main()
