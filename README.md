# plant-motion-gs

`plant-motion-gs` turns an existing plant 3D Gaussian Splatting `.ply` into a browser-viewable, procedurally animated plant asset. The preprocessing pipeline renders synthetic multiview images from the PLY, uses SAM2 automatic mask proposals, fuses the masks back onto Gaussian IDs, builds a plant organ graph, and writes runtime bindings for wind and hydration motion.

The project is intentionally split into two parts:

- **Python preprocessing**: `tools/ai_ply/run_pipeline.py`
- **Local web viewer**: `pnpm dev`

No sample plant scan is included. Place your own `plant.ply` in `apps/viewer/public/assets/`.

## Repository layout

```text
apps/viewer/              Local Three.js/Spark viewer
packages/core/            Shared asset types, organ graph, motion helpers
packages/spark-backend/   Spark-based 3DGS runtime
format/                   Asset manifest schema
tools/ai_ply/             PLY-to-organ preprocessing pipeline
```

## Requirements

- Node.js 20+
- pnpm 9+
- Python 3.10+
- A CUDA-capable PyTorch environment is strongly recommended for SAM2

The viewer uses Spark for 3DGS rendering. The preprocessing pipeline can use `gsplat` when available and falls back to a CPU surfel renderer otherwise.

## Install JavaScript dependencies

```bash
pnpm install
```

## Prepare the Python environment

Using a separate Python environment is recommended so PyTorch, CUDA, and SAM2 dependencies do not conflict with other projects.

```bash
conda create -n plant-motion-ai python=3.10 -y
conda activate plant-motion-ai

unset LD_LIBRARY_PATH
unset CUDA_HOME

python -m pip install -U pip setuptools wheel

pip install --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1

pip install -r tools/ai_ply/requirements.txt
pip install huggingface_hub

mkdir -p external
git clone https://github.com/facebookresearch/sam2.git external/sam2
cd external/sam2
SAM2_BUILD_CUDA=0 pip install -e .
cd ../..
```

Check the environment:

```bash
python - <<'PY'
import torch
print("torch", torch.__version__, torch.version.cuda, torch.cuda.is_available())
import sam2
print("sam2 import OK")
PY
```

## Add a plant scan

```bash
cp /path/to/plant.ply apps/viewer/public/assets/plant.ply
```

## Run preprocessing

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

If the plant is already upright, omit `--rotate-deg 180,0,0`. If the result is sideways, adjust the value, for example `--rotate-deg 0,0,90`.

The pipeline writes:

```text
apps/viewer/public/assets/plant.asset.json
apps/viewer/public/assets/plant.bindings.bin
apps/viewer/public/assets/plant.bindings.npz
apps/viewer/public/assets/plant.semantic.ply
apps/viewer/public/assets/plant.segmentation.report.json
```

Intermediate debugging output is written under `work/plant_ai/`.

## Start the viewer

```bash
pnpm dev
```

Open the local URL printed by Vite. The viewer exposes three main controls:

- `wind`: leaf flutter plus mild stem sway
- `hydration`: branch and leaf droop while the main stem remains mostly stable
- `growth`: reserved for future growth-stage blending

## Debugging output

Useful files for inspection:

```text
work/plant_ai/views/images/view_000.png
work/plant_ai/proposals/view_000/overlay.png
apps/viewer/public/assets/plant.semantic.ply
apps/viewer/public/assets/plant.segmentation.report.json
```

`plant.semantic.ply` can be opened in point-cloud tools to inspect semantic labels and organ assignment quality.

## Notes

- The preprocessing pipeline does not require the original training images or COLMAP data.
- SAM2 is used for class-agnostic part proposals; plant organ labels are inferred afterward in 3D.
- Runtime motion is driven by per-Gaussian bindings when `plant.bindings.bin` is present, with SDF organ regions as a fallback.
- Large or noisy scans may require tuning `--stem-segments`, `--max-leaves`, or `--leaf-min-points`.

## License

MIT
