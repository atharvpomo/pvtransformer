# PVTransformer (nuScenes mini)

Minimal PyTorch implementation of a PVTransformer-style 3D detector for nuScenes LiDAR.

## Project Files

- `pv_transformer.py` - training script (model, dataset loader, loss, train loop)
- `inference.py` - single-sample inference script using saved checkpoint
- `label.txt` - collapsed class definitions used in this project
- `checkpoints/` - saved `best.pth` and `last.pth`

## Classes

This repo uses 5 collapsed classes:

1. `vehicle` (`car`, `truck`, `bus`, `trailer`, `construction_vehicle`)
2. `two_wheeler` (`motorcycle`, `bicycle`)
3. `pedestrian`
4. `traffic_cone`
5. `barrier`

## Dataset

Configured for nuScenes mini:

- `NUSCENES_ROOT = "/home/atharvsh/Downloads/v1.0-mini"`
- `NUSCENES_VER = "v1.0-mini"`

Make sure the nuScenes mini folders/files are present under that path.

## Setup

From project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision nuscenes-devkit numpy scipy pyquaternion
```

## Train

```bash
source .venv/bin/activate
python pv_transformer.py
```

Outputs:

- `checkpoints/last.pth`
- `checkpoints/best.pth`

## Inference

Run inference on one sample:

```bash
source .venv/bin/activate
python inference.py --ckpt checkpoints/best.pth --split val --sample-idx 0 --topk 50 --score-thresh 0.01
```

Useful flags:

- `--sample-idx`: choose sample index from split
- `--topk`: number of candidates to decode
- `--score-thresh`: confidence threshold

If no detections appear, try a lower threshold (for example `0.001`).

## Notes

- Device is selected automatically in `pv_transformer.py` (`cuda` if available, else `cpu`).
- For low-memory GPUs, reduce workload in `Config`:
  - `BATCH_SIZE`
  - `MAX_NUM_VOXELS`
  - BEV resolution via `VOXEL_SIZE`
