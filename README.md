# PVTransformer (nuScenes mini)

PyTorch training script for a PVTransformer-style LiDAR detector on nuScenes mini TensorRT-friendly model ops.

## Files

- `pv_transformer.py` - training pipeline (dataset, model, loss, train/val loop)
- `inference.py` - checkpoint inference on a selected sample
- `export_onnx.py` - ONNX export utility for deployment flow
- `label.txt` - 5-class merged label definition
- `checkpoints/` - output directory for `best.pth` and `last.pth`

## Current Training Configuration

Configured in `pv_transformer.py`:

- Dataset:
  - `NUSCENES_ROOT = "/home/atharvsh/Downloads/v1.0-mini"`
  - `NUSCENES_VER = "v1.0-mini"`
- Memory-safe settings:
  - `VOXEL_SIZE = [0.4, 0.4, 8.0]`
  - `MAX_NUM_VOXELS = 20000`
  - `BATCH_SIZE = 1`
  - `NUM_WORKERS = 0`
  - `POINT_DEPTH = "FC-PV"` (lighter than `FC-PP-PV`)

## Class Merge (5 classes)

The script merges nuScenes categories into:

1. `vehicle` (`vehicle.car`, `vehicle.truck`, `vehicle.bus`, `vehicle.trailer`, `vehicle.construction.*`)
2. `two_wheeler` (`vehicle.motorcycle`, `vehicle.bicycle`)
3. `pedestrian` (`human.pedestrian.*`)
4. `traffic_cone` (`movable_object.trafficcone`)
5. `barrier` (`movable_object.barrier`)

## Setup

```bash
cd ~/pvtransformer
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision 
```

## Train

```bash
cd ~/pvtransformer
source .venv/bin/activate
python pv_transformer.py
```

Expected outputs:

- `checkpoints/last.pth`
- `checkpoints/best.pth`

## Inference

```bash
cd ~/pvtransformer
source .venv/bin/activate
python inference.py --ckpt checkpoints/best.pth --split val --sample-idx 0 --topk 50 --score-thresh 0.01
```

If no detections appear, try:

```bash
python inference.py --ckpt checkpoints/best.pth --split val --sample-idx 0 --topk 50 --score-thresh 0.001
```

## Troubleshooting

- **Database version not found**
  - Verify `NUSCENES_ROOT` and `NUSCENES_VER` in `pv_transformer.py`.
- **CUDA OOM**
  - Lower `MAX_NUM_VOXELS` (for example `10000`), or increase `VOXEL_SIZE` (for example `[0.5, 0.5, 8.0]`).
