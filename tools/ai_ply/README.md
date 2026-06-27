# AI preprocessing pipeline

Run the full pipeline from the repository root:

```bash
python tools/ai_ply/run_pipeline.py \
  --ply apps/viewer/public/assets/plant.ply \
  --asset-dir apps/viewer/public/assets \
  --work-dir work/plant_ai \
  --renderer auto \
  --up y \
  --image-size 1024 \
  --views 12 \
  --elevations=-10,15,35 \
  --model-id facebook/sam2.1-hiera-base-plus \
  --stem-segments 18 \
  --proposal-mode fine \
  --rotate-deg 180,0,0
```

The pipeline stages are:

1. Render AI-friendly multiview images from the 3DGS PLY.
2. Generate SAM2 automatic part proposals for each view.
3. Fuse 2D proposals back to Gaussian IDs.
4. Build a plant organ graph and write browser runtime bindings.

The viewer reads `plant.asset.json`, `plant.bindings.bin`, and `plant.ply` from `apps/viewer/public/assets/`.
